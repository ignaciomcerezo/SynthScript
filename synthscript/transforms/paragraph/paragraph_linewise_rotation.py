from math import cos, pi, sin
from typing import Literal

import cv2
import numpy as np
from shapely import bounds
from shapely.geometry import Polygon

from synthscript.shared.geometry_processing import affine_polygon_group
from synthscript.shared.image_processing import transform_stroke_channels
from synthscript.shared.parameters import Parameter
from synthscript.transforms.transforms import (
    ParagraphTransform,
    line_group_equivalent_type,
)


class ParagraphLinewiseRotation(ParagraphTransform):
    """
    Rotates the lines of a paragraph individually.
    """

    def __init__(
        self,
        absolute: float | Parameter,
        *,
        metric: Literal[
            "degrees",
            "pi radians",
            "radians",
        ] = "degrees",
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

        rotation = _rotation_degrees(self._absolute, self._metric)
        rectangles = bounds(polygons)
        centers = (rectangles[:, :2] + rectangles[:, 2:]) / 2.0
        return _rotate_lines(images, polygons, rotation, rectangles, centers)


def _rotation_degrees(angle: Parameter, metric: str) -> float:
    match metric:
        case "degrees":
            return float(angle())
        case "radians":
            return float(angle()) / np.pi * 180.0
        case "pi radians":
            return float(angle()) * 180.0
        case _:
            raise ValueError(f"Unknown metric: {metric}")


def _rotate_lines(
    images: list[np.ndarray],
    polygons: list[Polygon],
    angle: float,
    rectangles: np.ndarray,
    centers: np.ndarray,
) -> tuple[list[np.ndarray], list[Polygon]]:
    if polygons:
        # Match Shapely's angle conversion and zero snapping.
        radians = angle * pi / 180.0
        geo_c, geo_s = cos(radians), sin(radians)
        if abs(geo_c) < 2.5e-16:
            geo_c = 0.0
        if abs(geo_s) < 2.5e-16:
            geo_s = 0.0
        x, y = centers.T
        offsets = np.stack(
            (x - x * geo_c + y * geo_s, y - x * geo_s - y * geo_c), axis=-1
        )
        polygons = affine_polygon_group(
            polygons, (geo_c, -geo_s, geo_s, geo_c), offsets
        )

    theta = np.radians(angle)
    c, s = float(np.cos(theta)), float(np.sin(theta))
    affine_matrix = np.array([[c, -s, 0.0], [s, c, 0.0]], dtype=np.float32)
    for i, (image, orig, new, center) in enumerate(
        zip(
            images,
            rectangles,
            bounds(polygons),
            np.broadcast_to(centers, (len(polygons), 2)),
            strict=True,
        )
    ):
        orig_x0, orig_y0 = orig[:2]
        new_x0, new_y0, new_x1, new_y1 = new
        new_width = max(1, int(np.ceil(new_x1 - new_x0)))
        new_height = max(1, int(np.ceil(new_y1 - new_y0)))
        cx, cy = center
        tx = c * (orig_x0 - cx) - s * (orig_y0 - cy) + cx - new_x0
        ty = s * (orig_x0 - cx) + c * (orig_y0 - cy) + cy - new_y0

        affine_matrix[:, 2] = (tx, ty)
        images[i] = transform_stroke_channels(
            image,
            cv2.warpAffine,
            affine_matrix,
            (new_width, new_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return images, polygons
