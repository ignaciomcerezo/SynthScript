from collections.abc import Sequence

import numpy as np
from shapely.geometry import Polygon

from synthscript.shared.parameters import Parameter, TrimmedNormalDistribution
from synthscript.transforms.transforms import (
    PageTransform,
    line_group_equivalent_type,
)

from ._layout_helpers import (
    center_in_place,
    ordered_layout_axes,
    paragraph_bounds_centers,
    translate_polygon_groups,
)


class ParagraphSpacingJitter(PageTransform):
    """
    Adds vertical traslations between consecutive paragraphs.
    """

    def __init__(
        self,
        relative_gap_noise: Parameter | float | None = None,
        *,
        probability: float = 1,
    ):
        if relative_gap_noise is None:
            relative_gap_noise = TrimmedNormalDistribution(
                clip_low=-0.35,
                clip_high=0.35,
                mean=0.0,
                sigma=0.12,
            )
        self._relative_gap_noise = Parameter(relative_gap_noise)
        self.probability = probability
        low, _ = self._relative_gap_noise.bounds
        if low <= -1.0:
            raise ValueError(
                "relative_gap_noise must greater than -1 to preserve paragraph "
                "ordering."
            )
        self.may_cause_intersections = True

    def __call__(
        self,
        line_equivalent_groups: Sequence[line_group_equivalent_type],
    ) -> tuple[list[list[np.ndarray]], list[list[Polygon]]]:
        image_groups, polygon_groups = self._extract_polygon_and_image_groups(
            line_equivalent_groups
        )
        if len(polygon_groups) < 2:
            return image_groups, polygon_groups

        centers = paragraph_bounds_centers(polygon_groups)
        centers, reading_direction, _ = ordered_layout_axes(centers)

        cumulative_shift = np.zeros(len(centers), dtype=float)
        for i in range(1, len(centers)):
            step = centers[i] - centers[i - 1]
            original_gap = float(np.dot(step, reading_direction))
            if original_gap <= 0:
                original_gap = float(np.linalg.norm(step))
            if original_gap <= 0:
                continue

            relative_change = self._relative_gap_noise()
            new_gap = original_gap * (1.0 + relative_change)
            cumulative_shift[i] = cumulative_shift[i - 1] + (new_gap - original_gap)

        center_in_place(cumulative_shift)
        return image_groups, translate_polygon_groups(
            polygon_groups, reading_direction * cumulative_shift[:, None]
        )
