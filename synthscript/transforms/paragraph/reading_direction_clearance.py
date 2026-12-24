import numpy as np
from shapely.geometry import Polygon

from synthscript.shared.geometry_processing import translate_polygon_group
from synthscript.shared.parameters import Parameter
from synthscript.transforms.geometric_helpers.line_group_info import LineGroupInfo
from synthscript.transforms.transforms import (
    ParagraphTransform,
    line_group_equivalent_type,
)


class ReadingDirectionClearance(ParagraphTransform):
    """
    Spreads lines of a paragraph apart in the reading direction.
    """

    def __init__(
        self,
        relative_size_increment: Parameter | float,
        add_probabilistic_noise: bool = False,
        *,
        probability: float = 1,
    ):

        self._relative = Parameter(relative_size_increment)
        self.noise = add_probabilistic_noise
        self.probability = probability
        self.may_cause_intersections = True

    def __call__(
        self,
        line_equivalent_group: line_group_equivalent_type,
    ) -> tuple[list[np.ndarray], list[Polygon]]:
        images, polygons = self._extract_polygons_and_images(line_equivalent_group)
        count = len(polygons)
        if count < 2:
            raise ValueError("Paragraph too small")
        if len(images) != count:
            raise ValueError("The number of crops must match the number of polygons.")

        info = LineGroupInfo.from_polygons(polygons)

        reading_direction_norm = info.reading_direction / np.linalg.norm(
            info.reading_direction
        )

        size_in_reading_direction = abs(
            np.dot(info.centers[-1] - info.centers[0], reading_direction_norm)
        )

        total_displacement = size_in_reading_direction * self._relative()
        displacements = np.arange(count, dtype=float)
        steps = displacements[1:]
        if self.noise:
            steps += self.rng.random(count - 1)
            steps -= 2
        else:
            steps -= 1
        steps *= total_displacement / (count - 1)
        displacements[0] = -total_displacement / 2
        steps += displacements[0]

        offsets = reading_direction_norm * displacements[:, None]
        return images, translate_polygon_group(polygons, offsets)
