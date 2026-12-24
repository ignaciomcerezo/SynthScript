from collections.abc import Sequence
from itertools import islice

import numpy as np
import shapely
from shapely.geometry import Polygon

from synthscript.shared.geometry_processing import (
    group_convex_hulls,
    translate_polygon_group,
    union_rect_from_bounds,
)

_epsilon = 1e-12


def paragraph_hulls(polygon_groups: Sequence[Sequence[Polygon]]) -> list[Polygon]:
    """Return one convex hull per paragraph equivalent."""
    hulls = group_convex_hulls(polygon_groups)
    for polygons, area in zip(polygon_groups, shapely.area(hulls), strict=True):
        if not polygons:
            raise ValueError(
                "Interparagraph transforms cannot process an empty paragraph."
            )
        if area <= 0:
            raise ValueError("Paragraph geometry must have positive area.")
    return hulls


def polygon_center(polygon: Polygon) -> np.ndarray:
    x0, y0, x1, y1 = polygon.bounds
    return np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=float)


def paragraph_centers(hulls: Sequence[Polygon]) -> np.ndarray:
    rectangles = shapely.bounds(hulls)
    return (rectangles[:, :2] + rectangles[:, 2:]) / 2.0


def paragraph_bounds_centers(groups: Sequence[Sequence[Polygon]]) -> np.ndarray:
    centers = np.empty((len(groups), 2), dtype=float)
    for i, polygons in enumerate(groups):
        rectangles = shapely.bounds(polygons)
        if polygons and np.isfinite(rectangles).all() and shapely.area(polygons[0]) > 0:
            x0, y0, x1, y1 = union_rect_from_bounds(rectangles)
            centers[i] = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        else:
            centers[i] = polygon_center(paragraph_hulls([polygons])[0])
    return centers


def ordered_layout_axes(
    centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return paragraph centers, the INTER-PARAGRAPH reading direction, and its orthogonal
    axis.

    The elsewhere used reading direction is an intra-paragraph property.
    """
    if len(centers) < 2:
        reading_direction = np.array([0.0, 1.0], dtype=float)
    else:
        trend = centers[-1] - centers[0]
        norm = float(np.linalg.norm(trend))
        if norm <= _epsilon:
            successive = np.diff(centers, axis=0)
            trend = successive.sum(axis=0)
            norm = float(np.linalg.norm(trend))
        reading_direction = (
            np.array([0.0, 1.0], dtype=float) if norm <= _epsilon else trend / norm
        )

    orthogonal_direction = np.array(
        [-reading_direction[1], reading_direction[0]], dtype=float
    )
    return centers, reading_direction, orthogonal_direction


def projected_extention(polygon: Polygon, direction: np.ndarray) -> float:
    coords = np.asarray(polygon.exterior.coords, dtype=float)[:, :2]
    projections = coords @ direction
    return float(projections.max() - projections.min())


def median_extention(hulls: Sequence[Polygon], direction: np.ndarray) -> float:
    extents = np.array(
        [projected_extention(hull, direction) for hull in hulls], dtype=float
    )
    positive = extents[extents > _epsilon]
    if len(positive) == 0:
        raise ValueError("Could not determine a positive paragraph extent.")
    return float(np.median(positive))


def translate_polygon_groups(
    groups: Sequence[Sequence[Polygon]], offsets: np.ndarray
) -> list[list[Polygon]]:
    sizes = [len(group) for group in groups]
    polygons = [polygon for group in groups for polygon in group]
    translated = iter(
        translate_polygon_group(polygons, np.repeat(offsets, sizes, axis=0))
    )
    return [list(islice(translated, size)) for size in sizes]


def center_in_place(values: np.ndarray) -> None:
    if values.size:
        values -= float(np.mean(values))
