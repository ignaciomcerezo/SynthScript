from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from shapely.geometry import Polygon

from synthscript.shared.geometry_processing import translate_polygon_group
from synthscript.shared.parameters import (
    Parameter,
)
from synthscript.transforms.geometric_helpers.line_group_info import LineGroupInfo
from synthscript.transforms.transforms import (
    ParagraphFromLineTransform,
    line_group_equivalent_type,
)

_NOISES = Literal["linear", "wave", "from_amplitude_parameter", "zigzag"]
_PARAMETERS = Literal["period", "amplitude", "slope", "intercept"]
_NOISE2PARAMETERS: dict[_NOISES, list[_PARAMETERS]] = {
    "linear": ["slope", "intercept"],
    "wave": ["amplitude", "period"],
    "from_amplitude_parameter": ["amplitude"],
    "zigzag": ["amplitude"],
}

scalar = Parameter | float


@dataclass
class HorizontalMovement(ParagraphFromLineTransform):
    """
    Moves the lines in the direction orthogonal to the reading axis.
    """

    def __init__(
        self,
        noise_type: _NOISES,
        period: scalar | None = None,
        amplitude: scalar | None = None,
        slope: scalar | None = None,
        intercept: scalar | None = 0,
        *,
        probability: float = 1,
    ):
        self.noise_type = noise_type
        self.period = Parameter(period) if period is not None else None
        self.amplitude = Parameter(amplitude) if amplitude is not None else None
        self.slope = Parameter(slope) if slope is not None else None
        self.intercept = Parameter(intercept) if intercept is not None else None
        self.type2map: dict[
            _NOISES, Callable[[list[Polygon], LineGroupInfo, np.ndarray], list[Polygon]]
        ] = {
            "linear": self._call_linear_polygons,
            "wave": self._call_wave_polygons,
            "from_amplitude_parameter": self._call_random_polygons,
            "zigzag": self._call_zigzag_polygons,
        }
        self.probability = probability
        self._validate_parameters()
        self.may_cause_intersections = True

    def __repr__(self) -> str:
        return super().__repr__()

    def _validate_parameters(self):
        needed_parameters = _NOISE2PARAMETERS[self.noise_type]

        for parameter_name in needed_parameters:
            att_value = self.__getattribute__(parameter_name)
            if att_value is None:
                raise ValueError(
                    f"Noise type {self.noise_type} requires parameter "
                    f"{parameter_name} to be given a value."
                )

    def _call_linear_polygons(
        self,
        polygons: list[Polygon],
        info: LineGroupInfo,
        horizontal_direction: np.ndarray,
    ) -> list[Polygon]:

        first = info.centers[0]
        direction = info.reading_direction
        offsets = []
        intercept = self.intercept()  # ty: ignore[call-non-callable]
        slope = self.slope()  # ty: ignore[call-non-callable]
        for center in info.centers:
            distance_in_reading_dir = abs(np.dot(center - first, direction))
            delta = intercept + slope * distance_in_reading_dir
            offsets.append(delta * horizontal_direction)

        return translate_polygon_group(polygons, np.asarray(offsets))

    def _call_wave_polygons(
        self,
        polygons: list[Polygon],
        info: LineGroupInfo,
        horizontal_direction: np.ndarray,
    ) -> list[Polygon]:

        first = info.centers[0]
        direction = info.reading_direction
        offsets = []
        for center in info.centers:
            distance_in_reading_dir = abs(np.dot(center - first, direction))

            delta = self.amplitude() * np.cos(  # ty: ignore[call-non-callable]
                2 * np.pi * distance_in_reading_dir / self.period()  # ty: ignore[call-non-callable]
            )
            offsets.append(delta * horizontal_direction)

        return translate_polygon_group(polygons, np.asarray(offsets))

    def _call_zigzag_polygons(
        self,
        polygons: list[Polygon],
        info: LineGroupInfo,
        horizontal_direction: np.ndarray,
    ) -> list[Polygon]:
        offsets = []

        for i in range(len(polygons)):
            amplitude = self.amplitude()  # ty: ignore[call-non-callable]

            delta = amplitude if i % 2 == 0 else -amplitude

            offsets.append(horizontal_direction * delta)

        return translate_polygon_group(polygons, np.asarray(offsets))

    def _call_random_polygons(
        self,
        polygons: list[Polygon],
        info: LineGroupInfo,
        horizontal_direction: np.ndarray,
    ) -> list[Polygon]:

        offsets = [
            horizontal_direction * self.amplitude()  # ty: ignore[call-non-callable]
            for _ in polygons
        ]
        return translate_polygon_group(polygons, np.asarray(offsets))

    def __call__(
        self,
        line_equivalent_group: line_group_equivalent_type,
    ) -> tuple[list[np.ndarray], list[Polygon]]:
        images, polygons = self._extract_polygons_and_images(line_equivalent_group)
        info = LineGroupInfo.from_polygons(polygons)
        horizontal_direction = np.array([[0, -1], [1, 0]]) @ info.reading_direction
        polygons = self.type2map[self.noise_type](polygons, info, horizontal_direction)

        return images, polygons
