from dataclasses import dataclass

import numpy as np
import shapely
from shapely import Polygon

from synthscript.shared.geometry_processing import translate_polygon_group
from synthscript.shared.parameters import Vector2D

_EPSILON = 1e-12


def _coords_of(polygon: Polygon) -> np.ndarray:
    coords = np.asarray(polygon.exterior.coords, dtype=float)[:, :2]
    if len(coords) > 1 and np.allclose(coords[0], coords[-1]):
        coords = coords[:-1]
    return coords


def _polygon_axes(coords: np.ndarray) -> np.ndarray:
    """Return the outward edge normals of a convex polygon."""
    edges = np.roll(coords, -1, axis=0) - coords
    normals = np.column_stack((-edges[:, 1], edges[:, 0]))
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > _EPSILON
    return normals[valid] / lengths[valid, None]


@dataclass(slots=True)
class _SatPair:
    """SAT cache (translation-invariant) for pairs of convex polygons."""

    axes: np.ndarray
    min_a: np.ndarray
    max_a: np.ndarray
    min_b: np.ndarray
    max_b: np.ndarray

    @classmethod
    def from_coords(
        cls, coords_a: np.ndarray, coords_b: np.ndarray, axes: np.ndarray
    ) -> "_SatPair":
        if len(axes) == 0:
            empty = np.empty(0, dtype=float)
            return cls(axes, empty, empty, empty, empty)

        projections_a = coords_a @ axes.T
        projections_b = coords_b @ axes.T
        return cls(
            axes,
            projections_a.min(axis=0),
            projections_a.max(axis=0),
            projections_b.min(axis=0),
            projections_b.max(axis=0),
        )

    def minimum_translation_vector(
        self, shift_a: Vector2D, shift_b: Vector2D
    ) -> Vector2D | None:
        if len(self.axes) == 0:
            return None

        offset_a = self.axes @ shift_a
        offset_b = self.axes @ shift_b
        overlaps = self.max_a + offset_a
        lower = self.min_a + offset_a
        np.minimum(overlaps, self.max_b + offset_b, out=overlaps)
        np.maximum(lower, self.min_b + offset_b, out=lower)
        overlaps -= lower

        if np.any(overlaps <= 0):
            return None

        axis_index = int(np.argmin(overlaps))
        a = offset_a[axis_index]
        b = offset_b[axis_index]
        center_a = 0.5 * ((self.min_a[axis_index] + a) + (self.max_a[axis_index] + a))
        center_b = 0.5 * ((self.min_b[axis_index] + b) + (self.max_b[axis_index] + b))
        sign = 1.0 if center_b >= center_a else -1.0
        return self.axes[axis_index] * overlaps[axis_index] * sign


def separate_polygons(
    polygons: list[Polygon],
    *,
    delta: float = 5,
    max_iterations: int = 100,
    damping: float = 0.5,
    tol: float = 1e-3,
) -> tuple[list[Polygon], list[Vector2D]]:
    """Linearly translate convex polygons until they have ``delta`` clearance."""
    n = len(polygons)
    shifts = np.zeros((n, 2), dtype=float)
    if n <= 1:
        return list(polygons), [shift for shift in shifts]

    current = np.asarray(polygons, dtype=object)
    coords = [_coords_of(polygon) for polygon in polygons]
    centers = shapely.centroid(current)
    if shapely.is_empty(centers).any():
        centroids = np.array([(center.x, center.y) for center in centers], dtype=float)
    else:
        centroids = np.column_stack((shapely.get_x(centers), shapely.get_y(centers)))
    bounds = shapely.bounds(current)
    axes: dict[int, np.ndarray] = {}

    first, second = np.triu_indices(n, k=1)
    sat_pairs: dict[int, _SatPair] = {}
    moves = np.empty_like(shifts)

    for _ in range(max_iterations):
        moves.fill(0)
        any_adjustment = False

        # Filter all pairs in NumPy, retaining the original processing order.
        far_apart = (
            (bounds[first, 0] - delta > bounds[second, 2])
            | (bounds[first, 2] + delta < bounds[second, 0])
            | (bounds[first, 1] - delta > bounds[second, 3])
            | (bounds[first, 3] + delta < bounds[second, 1])
        )
        pairs = []
        distance_pairs = []
        for pair_index in np.flatnonzero(~far_apart):
            i, j = int(first[pair_index]), int(second[pair_index])
            sat_pair = sat_pairs.get(pair_index)
            if sat_pair is None:
                if i not in axes:
                    axes[i] = _polygon_axes(coords[i])
                if j not in axes:
                    axes[j] = _polygon_axes(coords[j])
                sat_pair = _SatPair.from_coords(
                    coords[i], coords[j], np.concatenate((axes[i], axes[j]))
                )
                sat_pairs[pair_index] = sat_pair

            mtv = sat_pair.minimum_translation_vector(shifts[i], shifts[j])
            pairs.append((i, j, mtv))
            if mtv is None:
                distance_pairs.append((i, j))

        distances = iter(())
        if distance_pairs:
            i_idx, j_idx = np.asarray(distance_pairs).T
            distances = iter(shapely.distance(current[i_idx], current[j_idx]))
        for i, j, mtv in pairs:
            if mtv is None:
                gap = float(next(distances))
                if gap >= delta:
                    continue

                direction = (centroids[j] + shifts[j]) - (centroids[i] + shifts[i])
                norm = np.linalg.norm(direction)
                direction = (
                    direction / norm if norm > _EPSILON else np.array([1.0, 0.0])
                )
                push = (delta - gap) * direction
            else:
                mtv_length = np.linalg.norm(mtv)
                push = mtv + delta * mtv / max(mtv_length, _EPSILON)

            half_push = 0.5 * damping * push
            moves[j] += half_push
            moves[i] -= half_push
            any_adjustment = True

        if not any_adjustment:
            break

        move_lengths_sq = np.einsum("ij,ij->i", moves, moves)
        moved = move_lengths_sq > _EPSILON**2
        if np.any(moved):
            current[moved] = translate_polygon_group(
                current[moved].tolist(), moves[moved]
            )
        for i in np.flatnonzero(moved):
            move = moves[i]
            shifts[i] += move
            bounds[i, (0, 2)] += move[0]
            bounds[i, (1, 3)] += move[1]

        if not np.any(moved) or float(move_lengths_sq.max()) < tol * tol:
            break

    return current.tolist(), [shift for shift in shifts]
