from collections.abc import Callable, Sequence
from typing import (
    Any,
    Literal,
)

from synthscript.datasets.base_annotation_dataset import (
    BaseAnnotationDataset,
    ClusterParams,
    RNGInput,
)
from synthscript.ocr_units import OCRPage

_OCRDataset_default_getitem_fields = Literal[
    "image",
    "text",
    "sindex",
    "context",
    "order",
    "id",
    "page_id",
]

_OCRDataset_formatter_signature = Callable[
    [dict[_OCRDataset_default_getitem_fields, Any]], Any
]


class OCRDataset(BaseAnnotationDataset):
    """
    Dataset variant intended to be used for OCR tasks. Takes as input a sequence of
    annotations (of type OCRPage). Sampling orders must be assigned through .orders
    before requesting an item.

    When an item is requested, the dataset deterministically chooses an item (taken from
    all possible contiguous clusters of lines of length one of the orders provided),
    transforms it using the transform given (via .set_transform()) and returns the crop,
    its transcription, and other data.

    The output may be formatted using .set_formatter().
    """

    def __init__(
        self,
        ocrpages: Sequence[OCRPage] | list[OCRPage],
        *,
        rng: RNGInput = None,
        cluster_transform_params: ClusterParams | None = None,
    ):
        super().__init__(
            ocrpages, rng=rng, cluster_transform_params=cluster_transform_params
        )
        self._formatter: _OCRDataset_formatter_signature | None = None

    def __repr__(self):
        return (
            f"<OCRDataset {len(self)} samples: {len(self._annotated_pages)}"
            f" pages using orders {self.orders}>"
        )

    def __getitem__(self, index: int):
        """
        Chooses a line cluster / paragraph / full page using only the available orders.
        Each sample is chosen uniformly, and applies the layout transforms defined.
        Finally, it applies the defined formatter to the sample.
        """

        sample = self.getitem_no_formatter(index)

        if self._formatter is None:
            return sample
        else:
            return self._formatter(sample)

    def getitem_no_formatter(self, index: int):
        """
        Chooses a line cluster / paragraph / full page using only the available orders
        as in the usual __getitem__ method defined for this class. Each sample is chosen
        uniformly, and applies the layout transforms defined.
        The formatter is NOT applied to the sample.
        """
        page, selected_line_ids, order, identifier = (
            self._gets_ann_ids_order_and_identifier(index)
        )

        synthetic_img = self.renderer.compose_image(selected_line_ids, page)
        synthetic_transcription = page.synthetic_transcription(selected_line_ids)
        sindex = page.synthetic_starting_index(selected_line_ids)

        # TODO: improve context generation - implement the use_previous_page_in_context
        # cluster parameter here
        context = page.full_transcription[:sindex] if sindex > 0 else ""

        sample: dict[_OCRDataset_default_getitem_fields, Any] = {
            "image": synthetic_img,
            "text": synthetic_transcription,
            "sindex": sindex,
            "context": context,
            "order": order,
            "id": identifier,
            "page_id": page.page_id,
        }

        return sample

    @property
    def formatter(self) -> _OCRDataset_formatter_signature | None:
        return self._formatter

    @formatter.setter
    def formatter(self, value: _OCRDataset_formatter_signature | None) -> None:
        self._formatter = value
