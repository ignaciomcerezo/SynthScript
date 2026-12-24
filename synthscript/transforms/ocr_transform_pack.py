from collections.abc import Iterator, Mapping
from itertools import chain
from types import MappingProxyType

import numpy as np
from shapely.geometry import Polygon

from synthscript.transforms import (
    LineTransform,
    PageTransform,
    ParagraphTransform,
)
from synthscript.transforms.geometric_helpers.intersection_correction import (
    avoid_line_intersections,
    avoid_paragraph_intersections,
)
from synthscript.transforms.transforms import OCRTransform


class OCRTransformPack:
    def __init__(
        self,
        avoid_intersections: bool = True,
        rng: np.random.Generator | int | None = None,
    ):
        self._line: list[LineTransform] = []
        self._paragraph: list[ParagraphTransform] = []
        self._page: list[PageTransform] = []

        self.avoid_intersections = avoid_intersections
        self.rng = rng

    @property
    def stages(self) -> Mapping[str, tuple[OCRTransform, ...]]:
        """Read-only stage snapshot in execution order; transforms retain identity."""
        return MappingProxyType(
            {
                "line": tuple(self._line),
                "paragraph": tuple(self._paragraph),
                "page": tuple(self._page),
            }
        )

    @property
    def transforms(self) -> tuple[OCRTransform, ...]:
        """Configured transforms in stage order, without exposing mutable lists."""
        return tuple(self._all_transforms())

    @property
    def rng(self) -> np.random.Generator:
        return self._rng

    @rng.setter
    def rng(self, value: np.random.Generator | int | None) -> None:
        self._rng = (
            value
            if isinstance(value, np.random.Generator)
            else np.random.default_rng(value)
        )
        for transform in tuple(self._all_transforms()):
            transform.rng = self._rng

    def _all_transforms(self) -> Iterator[OCRTransform]:
        return chain(self._line, self._paragraph, self._page)

    @property
    def is_identity(self) -> bool:
        return all(transform.probability == 0 for transform in self._all_transforms())

    @property
    def is_empty(self) -> bool:
        """Whether no transforms are configured (unlike probability-zero ones)."""
        return not (self._line or self._paragraph or self._page)

    @property
    def may_cause_intersections(self) -> bool:
        return any(
            transform.probability > 0 and transform.may_cause_intersections
            for transform in self._all_transforms()
        )

    def add_transform(
        self,
        transform: OCRTransform,
    ) -> None:
        """Append a supported OCR layout transform."""
        transform.rng = self._rng
        if isinstance(transform, LineTransform):
            self._line.append(transform)
        elif isinstance(transform, ParagraphTransform):
            self._paragraph.append(transform)
        elif isinstance(transform, PageTransform):
            self._page.append(transform)
        else:
            raise ValueError(f"Unsupported OCR transform type {type(transform)}.")

    def __call__(
        self,
        paragraph_eq_list: list[tuple[list[np.ndarray], list[Polygon]]],
    ) -> tuple[list[np.ndarray], list[Polygon]]:
        """
        Takes a list of image-list/polygon-list pairs representing each paragraph's
        crops and polygons.
        """

        needs_correction = False
        for i in range(len(paragraph_eq_list)):
            images, polygons = paragraph_eq_list[i]

            # Process each line
            if self._line or len(images) > len(polygons):
                for j in range(len(images)):
                    cur_image = images[j]
                    cur_polygon = polygons[j]
                    for transform in self._line:
                        if transform.should_apply():
                            cur_image, cur_polygon = transform(cur_image, cur_polygon)
                            needs_correction |= transform.may_cause_intersections
                    images[j] = cur_image
                    polygons[j] = cur_polygon

            current_paragraph = (images, polygons)

            # Process paragraph-level transforms
            for transform in self._paragraph:
                if transform.should_apply():
                    current_paragraph = transform(current_paragraph)
                    needs_correction |= transform.may_cause_intersections

            paragraph_eq_list[i] = current_paragraph

        # Process interparagraph transforms
        for transform in self._page:
            if transform.should_apply():
                paragraph_eq_list = list(
                    zip(*transform(paragraph_eq_list), strict=True)
                )
                needs_correction |= transform.may_cause_intersections

        if self.avoid_intersections and needs_correction:
            polys_by_par = [
                avoid_line_intersections(polygons) for _, polygons in paragraph_eq_list
            ]
            if len(polys_by_par) > 1:
                polys_by_par = avoid_paragraph_intersections(polys_by_par)
            polygons = [polygon for group in polys_by_par for polygon in group]
        else:
            polygons = [polygon for _, group in paragraph_eq_list for polygon in group]
        crops = [crop for images, _ in paragraph_eq_list for crop in images]

        return crops, polygons
