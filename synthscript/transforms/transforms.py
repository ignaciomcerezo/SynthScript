from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from copy import copy
from types import MappingProxyType
from typing import Any

import numpy as np
import shapely
from shapely.geometry import Polygon

from synthscript.ocr_units import OCRLine, OCRParagraph
from synthscript.shared.configuration import configuration_representation
from synthscript.shared.parameters import RandomizedParameter, RNGInput

line_group_equivalent_type = (
    OCRParagraph
    | OCRParagraph
    | Sequence[OCRLine]
    | tuple[Sequence[np.ndarray], Sequence[Polygon]]
)


class _RandomizedTransform:
    @property
    def parameters(self) -> Mapping[str, Any]:
        """Read-only parameter snapshot, retaining parameter object identity.

        Custom transforms can override this property to declare their public
        configuration explicitly. RNG and internal dispatch state are excluded.
        """
        return MappingProxyType(
            {
                name.lstrip("_"): value
                for name, value in vars(self).items()
                if name
                not in {"_rng", "_probability", "may_cause_intersections", "type2map"}
            }
        )

    def get_config(self) -> dict[str, Any]:
        """Return an inspection snapshot without sampling any parameters."""
        return {
            "name": type(self).__name__,
            "arguments": configuration_representation(self.parameters),
            "probability": self.probability,
        }

    @property
    def probability(self) -> float:
        return getattr(self, "_probability", 1.0)

    @probability.setter
    def probability(self, value: float) -> None:
        if not 0 <= value <= 1:
            raise ValueError("Transform probability must lie between 0 and 1.")
        self._probability = value

    def should_apply(self) -> bool:
        probability = self.probability
        return probability == 1 or (probability > 0 and self.rng.random() < probability)

    def __repr__(self) -> str:
        arguments = [f"{name}={value!r}" for name, value in self.parameters.items()]
        arguments.append(f"probability={self.probability!r}")
        return f"{type(self).__name__}({', '.join(arguments)})"

    @property
    def rng(self) -> np.random.Generator:
        if not hasattr(self, "_rng"):
            self._rng = np.random.default_rng()
        return self._rng

    @rng.setter
    def rng(self, value: RNGInput) -> None:
        self._rng = (
            value
            if isinstance(value, np.random.Generator)
            else np.random.default_rng(value)
        )
        for attribute in vars(self).values():
            if isinstance(attribute, (RandomizedParameter, _RandomizedTransform)):
                attribute.rng = self._rng


class OCRTransform(_RandomizedTransform, ABC):
    may_cause_intersections: bool

    @abstractmethod
    def __call__(self, *args, **kwargs):
        raise NotImplementedError


class LineTransform(OCRTransform):
    """
    Base transform to be applied over individual lines, as stretching
    a single line or distorting it.

    It receives a KA crop (ink, alpha) and its corresponding polygon.
    """

    @abstractmethod
    def __call__(
        self, image: np.ndarray, polygon: Polygon
    ) -> tuple[np.ndarray, shapely.Polygon]:
        raise NotImplementedError

    def bulk_transform(
        self,
        line_equivalent_group: line_group_equivalent_type,
    ) -> tuple[list[np.ndarray], list[Polygon]]:
        new_imgs, new_polygons = [], []

        for img, poly in zip(
            *self._extract_polygons_and_images(line_equivalent_group), strict=True
        ):
            new_img, new_polygon = self(img, poly)
            new_imgs.append(new_img)
            new_polygons.append(new_polygon)

        return new_imgs, new_polygons

    def in_place(self, line: OCRLine) -> None:
        """
        Transforms the polygon and image of a Line instance in-place.
        """
        img, poly = self(line.crop, line.polygon)
        line.crop = img
        line.polygon = poly

    @staticmethod
    def _extract_polygons_and_images(
        line_equivalent_group: line_group_equivalent_type,
    ) -> tuple[list[np.ndarray], list[shapely.Polygon]]:
        if isinstance(line_equivalent_group, tuple) and isinstance(
            line_equivalent_group[0], list
        ):
            return (
                copy(line_equivalent_group[0]),
                copy(line_equivalent_group[1]),
            )  # ty: ignore[invalid-return-type]
        return (
            [
                line.crop  # ty: ignore[unresolved-attribute]
                for line in line_equivalent_group
            ],
            [
                line.polygon  # ty: ignore[unresolved-attribute]
                for line in line_equivalent_group
            ],
        )

    @staticmethod
    def _extract_polygon_and_image(line: OCRLine) -> tuple[np.ndarray, shapely.Polygon]:
        return line.crop, line.polygon


class ParagraphTransform(OCRTransform):
    """
    Base transform to be applied to a paragraph or group of lines, for example shears,
    paragraph rotations (both linewise and paragraphwise) or relative line movements.

    It is called over groups of stroke images with their respective polygons.
    Base class used to modify layouts for individual paragraphs.
    """

    @abstractmethod
    def __call__(
        self,
        line_equivalent_group: line_group_equivalent_type,
    ) -> tuple[list[np.ndarray], list[Polygon]]:
        raise NotImplementedError

    @staticmethod
    def from_linewise(transform: LineTransform, *, probability: float | None = None):
        return ParagraphFromLineTransform(
            transform,
            probability=transform.probability if probability is None else probability,
        )

    def in_place(
        self,
        line_group: OCRParagraph | Sequence[OCRLine],
    ) -> None:
        imgs, polys = self(line_group)
        for line, img, poly in zip(line_group, imgs, polys, strict=True):
            line.crop = img
            line.polygon = poly

    @staticmethod
    def _extract_polygons_and_images(
        line_equivalent_group: (
            OCRParagraph
            | Sequence[OCRLine]
            | tuple[Sequence[np.ndarray], Sequence[shapely.Polygon]]
        ),
    ) -> tuple[list[np.ndarray], list[shapely.Polygon]]:
        if isinstance(line_equivalent_group, tuple) and isinstance(
            line_equivalent_group[0], list
        ):
            return (
                copy(line_equivalent_group[0]),
                copy(line_equivalent_group[1]),
            )  # ty: ignore[invalid-return-type]
        return (
            [
                line.crop  # ty: ignore[unresolved-attribute]
                for line in line_equivalent_group
            ],
            [
                line.polygon  # ty: ignore[unresolved-attribute]
                for line in line_equivalent_group
            ],
        )

    @staticmethod
    def _extract_polygon_and_image(line: OCRLine) -> tuple[np.ndarray, shapely.Polygon]:
        return line.crop, line.polygon


class ParagraphFromLineTransform(ParagraphTransform):
    """
    LineTransform turned ParagraphTransform by applying it to all lines in a paragraph.
    """

    def __init__(self, transform: LineTransform, *, probability: float = 1):
        self._transform = transform
        self.probability = probability
        self.may_cause_intersections = transform.may_cause_intersections

    def __call__(
        self,
        line_equivalent_group: line_group_equivalent_type,
    ) -> tuple[list[np.ndarray], list[shapely.Polygon]]:
        return self._transform.bulk_transform(line_equivalent_group)


class PageTransform(OCRTransform):
    """
    Base transform to be applied to a complete page divided in paragraphs.

    For example paragraphs separation, global page rotation, etc.
    """

    @abstractmethod
    def __call__(
        self,
        line_equivalent_groups: Sequence[
            OCRParagraph
            | Sequence[OCRLine]
            | tuple[Sequence[np.ndarray], Sequence[Polygon]]
        ],
    ) -> tuple[list[list[np.ndarray]], list[list[Polygon]]]:
        raise NotImplementedError

    def in_place(self, line_groups: Sequence[OCRParagraph | Sequence[OCRLine]]) -> None:
        img_groups, poly_groups = self(line_groups)

        for line_group, img_group, poly_group in zip(
            line_groups, img_groups, poly_groups, strict=True
        ):
            for line, img, poly in zip(line_group, img_group, poly_group, strict=True):
                line.crop = img
                line.polygon = poly

    @staticmethod
    def _extract_polygon_and_image_groups(
        line_equivalent_groups: Sequence[line_group_equivalent_type,],
    ) -> tuple[list[list[np.ndarray]], list[list[Polygon]]]:

        image_groups = []
        polygon_groups = []
        for element in line_equivalent_groups:
            images, polygons = ParagraphTransform._extract_polygons_and_images(element)
            image_groups.append(images)
            polygon_groups.append(polygons)

        return image_groups, polygon_groups


class ImageTransform(_RandomizedTransform, ABC):
    may_cause_intersections = False

    @abstractmethod
    def __call__(self, image: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class StrokeTransform(ImageTransform, ABC):
    """
    Stroke-only base image transform. Preserve the KA channel order.
    """

    @abstractmethod
    def __call__(self, image: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class BackgroundTransform(ImageTransform, ABC):
    """
    Background-only base image transform.
    """

    @abstractmethod
    def __call__(self, image: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class GlobalImageTransform(ImageTransform, ABC):
    """
    Base transforms for modifying the complete image.
    """

    @abstractmethod
    def __call__(self, image: np.ndarray) -> np.ndarray:
        raise NotImplementedError


DatasetTransform = OCRTransform | ImageTransform
