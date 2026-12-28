from abc import abstractmethod
from collections.abc import Sequence

import cv2
import numpy as np
import shapely
from shapely import Polygon

from synthscript.shared.image_processing import transform_stroke_channels
from synthscript.shared.parameters import Parameter
from synthscript.transforms.geometric_helpers.line_group_info import LineGroupInfo
from synthscript.transforms.transforms import (
    ParagraphTransform,
    line_group_equivalent_type,
)


class _DirectionalArchWarp(ParagraphTransform):
    """
    Shared function for warping a group of lines along the two
    paragraph-relevant axis.
    Each subclasses chooses two axes:
        1. The domain, where distance is measured.
        2. The orthogonal, where displacement occurs.
    In VerticalWarp and HorizontalWarp, this directions are
    derived from the paragraph's reading direction.

    Positive amplitude bows thhe domain range towards the displacement
    direction.
    """

    def __init__(
        self,
        amplitude: Parameter | float,
        *,
        segmentation_thinness: int = 10,
        probability: float = 1,
    ):
        self.amplitude = Parameter(amplitude)
        self.segmentation_thinness = segmentation_thinness
        self.probability = probability
        self.may_cause_intersections = True

    def __call__(
        self,
        line_equivalent_group: line_group_equivalent_type,
    ) -> tuple[list[np.ndarray], list[Polygon]]:
        images, polygons = self._extract_polygons_and_images(line_equivalent_group)

        if not polygons:
            return images, list(polygons)

        info = LineGroupInfo.from_polygons(polygons)
        reading_dir = info.reading_direction
        orthogonal_dir = LineGroupInfo.compute_orthogonal_direction(
            info.centers, reading_dir
        )

        domain_dir, disp_dir = self._axes(reading_dir, orthogonal_dir)

        domain_min, domain_max = self._domain_bounds(polygons, domain_dir)

        new_images = []

        amplitude = self.amplitude()
        new_polygons = self._apply_arch_polygons(
            polygons, amplitude, domain_dir, disp_dir, domain_min, domain_max
        )
        for image, orig_bounds, new_bounds in zip(
            images, info.line_bounds, shapely.bounds(new_polygons), strict=True
        ):
            new_images.append(
                self._apply_arch_img(
                    image,
                    amplitude,
                    domain_dir,
                    disp_dir,
                    domain_min,
                    domain_max,
                    orig_bounds,
                    new_bounds,
                )
            )

        return new_images, new_polygons

    @abstractmethod
    def _axes(
        self, reading_dir: np.ndarray, orthogonal_dir: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns (domain_dir, displacement_dir). Overridden per subclass."""
        raise NotImplementedError

    @staticmethod
    def _domain_bounds(
        polygons: Sequence[Polygon], domain_dir: np.ndarray
    ) -> tuple[float, float]:
        proj_min = np.inf
        proj_max = -np.inf

        for polygon in polygons:
            coords = np.asarray(polygon.exterior.coords, dtype=float)[:, :2]
            projections = coords @ domain_dir
            proj_min = min(proj_min, float(projections.min()))
            proj_max = max(proj_max, float(projections.max()))

        return proj_min, proj_max

    @staticmethod
    def _displacement(x_norm: np.ndarray, amplitude: float) -> np.ndarray:
        np.square(x_norm, out=x_norm)
        if amplitude >= 0:
            np.subtract(1.0, x_norm, out=x_norm)
        np.multiply(abs(amplitude), x_norm, out=x_norm)
        return x_norm

    def _apply_arch_polygons(
        self,
        polygons: Sequence[Polygon],
        amplitude: float,
        domain_dir: np.ndarray,
        disp_dir: np.ndarray,
        domain_min: float,
        domain_max: float,
    ) -> list[Polygon]:
        densified = shapely.segmentize(polygons, self.segmentation_thinness)
        domain_width = domain_max - domain_min

        def vectorized_mapping(coords: np.ndarray) -> np.ndarray:
            out = np.empty_like(coords, dtype=np.float64)
            xy = coords[:, :2]

            u = xy @ domain_dir
            v = xy @ disp_dir

            if domain_width == 0:
                x_norm = np.zeros_like(u)
            else:
                x_norm = (2.0 * u - (domain_max + domain_min)) / domain_width

            v += self._displacement(x_norm, amplitude)

            out[:, 0] = u * domain_dir[0] + v * disp_dir[0]
            out[:, 1] = u * domain_dir[1] + v * disp_dir[1]

            return out

        return shapely.transform(densified, vectorized_mapping).tolist()

    def _apply_arch_img(
        self,
        image: np.ndarray,
        amplitude: float,
        domain_dir: np.ndarray,
        disp_dir: np.ndarray,
        domain_min: float,
        domain_max: float,
        orig_bounds: Sequence[float],
        new_bounds: Sequence[float],
    ) -> np.ndarray:
        """
        Applies the same warp to the line's raster image via cv2.remap.
        """

        orig_box_x0, orig_box_y0, _, _ = orig_bounds
        new_box_x0, new_box_y0, new_box_x2, new_box_y2 = new_bounds

        new_width = max(1, int(np.ceil(new_box_x2 - new_box_x0)))
        new_height = max(1, int(np.ceil(new_box_y2 - new_box_y0)))

        # Broadcast coordinate axes instead of allocating four full-size grids.
        # The float64 arithmetic and final float32 remap coordinates stay the same.
        x_global = new_box_x0 + np.arange(new_width)[None, :]
        y_global = new_box_y0 + np.arange(new_height)[:, None]

        u = x_global * domain_dir[0] + y_global * domain_dir[1]
        v = x_global * disp_dir[0] + y_global * disp_dir[1]

        domain_width = domain_max - domain_min
        if domain_width == 0:
            x_norm = np.zeros_like(u, dtype=np.float32)
        else:
            x_norm = 2.0 * u
            x_norm -= domain_max + domain_min
            x_norm /= domain_width

        v -= self._displacement(x_norm, amplitude)
        scratch = x_norm if x_norm.dtype == u.dtype else np.empty_like(u)
        coords = np.empty_like(u)
        maps = []
        for domain, displacement, origin in zip(
            domain_dir, disp_dir, (orig_box_x0, orig_box_y0), strict=True
        ):
            np.multiply(u, domain, out=coords)
            np.multiply(v, displacement, out=scratch)
            coords += scratch
            coords -= origin
            maps.append(coords.astype(np.float32))

        return transform_stroke_channels(
            image,
            cv2.remap,
            maps[0],
            maps[1],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
