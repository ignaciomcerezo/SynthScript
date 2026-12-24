from collections.abc import Sequence

import numpy as np
import shapely
from shapely import MultiPolygon, Polygon, bounds
from shapely.affinity import affine_transform


def calculate_reading_angle(polygon: Polygon) -> float:
    """
    Calculates the reading angle of a box fixing the longest side of its oriented
    bounding box.
    """
    return _rectangle_reading_angle(polygon.minimum_rotated_rectangle)


def calculate_reading_angles(polygons: Sequence[Polygon | MultiPolygon]) -> list[float]:
    return [
        _rectangle_reading_angle(rectangle)
        for rectangle in shapely.oriented_envelope(polygons)
    ]


def _rectangle_reading_angle(rectangle: Polygon) -> float:
    coords = rectangle.exterior.coords
    first, second, third = coords[0], coords[1], coords[2]

    dx_a = second[0] - first[0]
    dy_a = second[1] - first[1]
    len_a = np.hypot(dx_a, dy_a)

    dx_b = third[0] - second[0]
    dy_b = third[1] - second[1]
    len_b = np.hypot(dx_b, dy_b)

    if len_a >= len_b:
        dx, dy = dx_a, dy_a
    else:
        dx, dy = dx_b, dy_b

    angle_rad = float(np.arctan2(dy, dx))
    angle_deg = float(np.degrees(angle_rad))

    if angle_deg > 90:
        angle_deg -= 180
    elif angle_deg < -90:
        angle_deg += 180

    return angle_deg


def get_union_rect(polys: Sequence[Polygon]) -> tuple[float, float, float, float]:
    """
    Given a list of polygons, returns their bounding box.
    """
    if not polys:
        raise ValueError(
            "Cannot extract a union rectangle from an empty sequence of polygons."
        )
    if len(polys) == 1:
        return polys[0].bounds
    return union_rect_from_bounds(bounds(polys))


def union_rect_from_bounds(rectangles: np.ndarray) -> tuple[float, float, float, float]:
    x0, y0 = rectangles[:, :2].min(axis=0)
    xf, yf = rectangles[:, 2:].max(axis=0)
    return float(x0), float(y0), float(xf), float(yf)


def affine_polygon_group(
    polygons: Sequence[Polygon],
    matrix: tuple[float, float, float, float],
    offsets: tuple[float, float] | np.ndarray,
) -> list[Polygon]:
    offsets = np.asarray(offsets, dtype=float)
    if (
        len(polygons) <= 1
        or shapely.has_z(polygons).any()
        or shapely.is_empty(polygons).any()
    ):
        return [
            polygon if polygon.is_empty else affine_transform(polygon, (*matrix, x, y))
            for polygon, (x, y) in zip(
                polygons, np.broadcast_to(offsets, (len(polygons), 2)), strict=True
            )
        ]

    if offsets.ndim == 2:
        offsets = np.repeat(offsets, shapely.get_num_coordinates(polygons), axis=0)
    xoff, yoff = offsets.T
    a, b, d, e = matrix

    def transform(coords: np.ndarray) -> np.ndarray:
        x, y = coords.T
        out = np.empty_like(coords)
        out[:, 0] = a * x + b * y + xoff
        out[:, 1] = d * x + e * y + yoff
        return out

    return shapely.transform(polygons, transform).tolist()


def translate_polygon_group(
    polygons: Sequence[Polygon], offsets: tuple[float, float] | np.ndarray
) -> list[Polygon]:
    return affine_polygon_group(polygons, (1.0, 0.0, 0.0, 1.0), offsets)


def group_convex_hulls(groups: Sequence[Sequence[Polygon]]) -> list[Polygon]:
    if not groups or not all(groups):
        return [shapely.GeometryCollection(group).convex_hull for group in groups]
    polygons = [polygon for group in groups for polygon in group]
    indices = np.repeat(np.arange(len(groups)), [len(group) for group in groups])
    return shapely.convex_hull(
        shapely.geometrycollections(polygons, indices=indices)
    ).tolist()
