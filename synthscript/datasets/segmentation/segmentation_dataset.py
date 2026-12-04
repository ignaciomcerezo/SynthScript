from collections.abc import Sequence
from typing import Any

import numpy as np
from shapely.geometry import Polygon

from synthscript.datasets.base_annotation_dataset import (
    BaseAnnotationDataset,
    ClusterParams,
    RNGInput,
)
from synthscript.datasets.segmentation.formatters import _formatter_type
from synthscript.ocr_units import OCRPage


class SegmentationDataset(BaseAnnotationDataset):
    """
    Dataset variant intended to be used for line segmentation training. Takes as input a
    sequence of annotations (of type AnnotatedPage). Sampling orders must be assigned
    through .orders before requesting an item.

    When an item is requested, the dataset deterministically chooses an item (taken from
    all possible contiguous clusters of lines of length one of the orders provided),
    transforms it using the transform given (via .set_transform()) and returns the crop
    and line polygons.

    The historical direct-dataset default returns rotated rectangles. The YOLO
    segmentation trainer requires an explicit return_bounding_boxes choice to
    distinguish polygon masks (False) from intentional rectangle masks (True).
    """

    def __init__(
        self,
        annotations: Sequence[OCRPage],
        *,
        rng: RNGInput = None,
        return_bounding_boxes: bool | None = None,
        cluster_transform_params: ClusterParams | None = None,
    ):
        super().__init__(
            annotations, rng=rng, cluster_transform_params=cluster_transform_params
        )
        self._return_bounding_boxes = True
        self._explicit_targets = False
        if return_bounding_boxes is not None:
            self.return_bounding_boxes = return_bounding_boxes
        self._formatter: _formatter_type | None = None

    def __repr__(self):
        return (
            f"<OCRDataset ({len(self)} samples: {len(self._annotated_pages)}"
            f" pages using orders {self.orders})>"
        )

    def __getitem__(self, index: int) -> Any:
        image, polygons = self.getitem_no_formatter(index)
        if self._formatter is None:
            return image, polygons
        return self._formatter(image, polygons, index)

    def getitem_no_formatter(self, index: int) -> tuple[np.ndarray, list[Polygon]]:
        """
        Chooses a line cluster/paragraph/full page according to the available orders.
        Each sample is chosen uniformly, and applies the layout transforms defined.
        The formatter is not applied.
        """
        page, selected_line_ids, _, _ = self._gets_ann_ids_order_and_identifier(index)

        image, polygons = self.renderer.compose(selected_line_ids, page)

        if not self.return_bounding_boxes:
            return image, polygons
        else:
            return image, [polygon.minimum_rotated_rectangle for polygon in polygons]

    @property
    def return_bounding_boxes(self) -> bool:
        return self._return_bounding_boxes

    @return_bounding_boxes.setter
    def return_bounding_boxes(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise ValueError("return_bounding_boxes must be a bool.")
        self._return_bounding_boxes = value
        self._explicit_targets = True

    def validate_segmentation_targets(self) -> None:
        """Require an intentional choice between polygon and rectangle masks."""
        if not self._explicit_targets:
            raise ValueError(
                "Choose segmentation targets explicitly: set "
                "return_bounding_boxes=False for polygon masks, or True "
                "to intentionally train on rotated-rectangle masks."
            )

    @property
    def formatter(self) -> _formatter_type | None:
        """Optional callable receiving (image, polygons, index) after rendering."""
        return self._formatter

    @formatter.setter
    def formatter(self, value: _formatter_type | None) -> None:
        self._formatter = value

    def collate_fn(self, batch):
        """Use the formatter's collator if provided, otherwise PyTorch's default"""
        collator = getattr(self._formatter, "collate_fn", None)
        if collator is None:
            from torch.utils.data import default_collate

            collator = default_collate
        return collator(batch)
