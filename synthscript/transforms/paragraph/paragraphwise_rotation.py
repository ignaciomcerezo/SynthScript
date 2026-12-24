import numpy as np
from shapely import Polygon, bounds

from synthscript.shared.geometry_processing import union_rect_from_bounds
from synthscript.shared.parameters import Parameter
from synthscript.transforms.paragraph.paragraph_linewise_rotation import (
    _rotate_lines,
    _rotation_degrees,
)
from synthscript.transforms.transforms import (
    ParagraphTransform,
    line_group_equivalent_type,
)


class ParagraphwiseRotation(ParagraphTransform):
    """
    Rotates a whole paragraph around its centroid.
    """

    def __init__(
        self,
        absolute: Parameter | float,
        *,
        metric: str = "degrees",
        probability: float = 1,
    ):
        self._absolute = Parameter(absolute)
        self._metric = metric
        self.probability = probability
        self.may_cause_intersections = True

    def __call__(
        self,
        line_equivalent_group: line_group_equivalent_type,
    ) -> tuple[list[np.ndarray], list[Polygon]]:
        images, polygons = self._extract_polygons_and_images(line_equivalent_group)

        if not polygons:
            return images, polygons

        rectangles = bounds(polygons)
        if np.any(np.isnan(rectangles)):
            x0, y0, x1, y1 = rectangles.T
            min_x, min_y, max_x, max_y = min(x0), min(y0), max(x1), max(y1)
        else:
            min_x, min_y, max_x, max_y = union_rect_from_bounds(rectangles)
        center = np.array(((min_x + max_x) / 2.0, (min_y + max_y) / 2.0))
        rotation = _rotation_degrees(self._absolute, self._metric)
        return _rotate_lines(images, polygons, rotation, rectangles, center)
