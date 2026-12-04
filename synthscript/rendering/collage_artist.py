from collections.abc import Callable, Sequence
from typing import Literal

import cv2
import numpy as np
import shapely
from shapely.affinity import translate
from shapely.geometry import Polygon

from synthscript.ocr_units import OCRPage
from synthscript.ocr_units.ocr_line import OCRLine
from synthscript.shared.geometry_processing import (
    get_union_rect,
    union_rect_from_bounds,
)
from synthscript.shared.image_processing import crop_or_resize
from synthscript.transforms.image_transform_pack import ImageTransformPack
from synthscript.transforms.ocr_transform_pack import OCRTransformPack

StrokeTransformCallable = Callable[[list[np.ndarray]], list[np.ndarray]]
ImageTransformCallable = Callable[[np.ndarray], np.ndarray]


class Margins:
    def __init__(self, *, left: int, right: int, bottom: int, top: int):
        self.left = left
        self.right = right
        self.bottom = bottom
        self.top = top

    @property
    def left(self) -> int:
        return self._left

    @left.setter
    def left(self, value: int) -> None:
        if value < 0:
            raise ValueError("Margin sizes must all be non-negative.")
        self._left = value

    @property
    def right(self) -> int:
        return self._right

    @right.setter
    def right(self, value: int) -> None:
        if value < 0:
            raise ValueError("Margin sizes must all be non-negative.")
        self._right = value

    @property
    def top(self) -> int:
        return self._top

    @top.setter
    def top(self, value: int) -> None:
        if value < 0:
            raise ValueError("Margin sizes must all be non-negative.")
        self._top = value

    @property
    def bottom(self) -> int:
        return self._bottom

    @bottom.setter
    def bottom(self, value: int) -> None:
        if value < 0:
            raise ValueError("Margin sizes must all be non-negative.")
        self._bottom = value


class CollageArtist:
    def __init__(
        self,
        tight_layout: bool = True,
        margins: (
            int | dict[Literal["left", "right", "top", "bottom"], int] | Margins
        ) = 0,
        mixed_transforms: OCRTransformPack | None = None,
        pure_image_transforms: ImageTransformPack | None = None,
        refit_polygons: bool = True,
        overlay_polygons: bool = False,
        overlay_mbr: bool = False,
    ):
        self.tight_layout = tight_layout
        self._configure_margins(margins)
        self.img_poly_transform = mixed_transforms
        self.pure_image_transform = pure_image_transforms
        self.refit_polygons = refit_polygons
        self.overlay_polygons = overlay_polygons
        self.overlay_mbr = overlay_mbr

    def _configure_margins(
        self,
        margins: int | dict[Literal["left", "right", "top", "bottom"], int] | Margins,
    ) -> None:
        if isinstance(margins, Margins):
            margin_sizes = {
                "left": margins.left,
                "right": margins.right,
                "top": margins.top,
                "bottom": margins.bottom,
            }
        else:
            margin_sizes = {
                "left": (margins["left"] if isinstance(margins, dict) else margins),
                "right": (margins["right"] if isinstance(margins, dict) else margins),
                "top": (margins["top"] if isinstance(margins, dict) else margins),
                "bottom": (margins["bottom"] if isinstance(margins, dict) else margins),
            }

        self._margins = Margins(**margin_sizes)

    @property
    def margins(self) -> Margins:
        return self._margins

    @margins.setter
    def margins(
        self,
        value: int | dict[Literal["left", "right", "top", "bottom"], int] | Margins,
    ) -> None:
        self._configure_margins(value)

    def compose(
        self,
        line_ids: Sequence[str],
        page: OCRPage,
    ) -> tuple[np.ndarray, list[Polygon]]:
        return self._raw_compose(
            self._select_lines(line_ids, page), page.image_dimensions, page.background
        )

    def compose_image(self, line_ids: Sequence[str], page: OCRPage) -> np.ndarray:
        """Compose an OCR image without refitting polygons that will be discarded."""
        if type(self) is not CollageArtist:
            # Preserve custom rendering implemented by existing subclasses.
            return self.compose(line_ids, page)[0]
        return self._raw_compose(
            self._select_lines(line_ids, page),
            page.image_dimensions,
            page.background,
            return_polygons=False,
        )[0]

    @staticmethod
    def _select_lines(line_ids: Sequence[str], page: OCRPage) -> set[OCRLine]:
        if line_ids == "all":
            line_ids = set(page.lines.keys())

        if not isinstance(line_ids, (set, list)):
            raise ValueError(
                "line_ids must be a set[str], list[str], or 'all'; got "
                f"{type(line_ids)}"
            )
        if len(line_ids) != len(set(line_ids)):
            raise ValueError("Duplicate line_ids passed to synthetic_manuscript.")

        return {page.lines[line_id] for line_id in line_ids}

    def _raw_compose(
        self,
        lines: set[OCRLine],
        image_dimensions: tuple[int, int],
        background: np.ndarray,
        *,
        return_polygons: bool = True,
    ) -> tuple[np.ndarray, list[Polygon]]:

        if self.img_poly_transform is not None:
            ordered_lines = sorted(
                lines,
                key=lambda line: int(
                    line.sindex  # ty: ignore[invalid-argument-type]
                ),
            )
            if (
                type(self.img_poly_transform) is OCRTransformPack
                and self.img_poly_transform.is_empty
            ):
                crops = [line.crop for line in ordered_lines]
                polygons = [line.polygon for line in ordered_lines]
            else:
                line_groups = self._group_sorted_by_paragraph(ordered_lines)
                paragraph_equivalent_pairs = [
                    (
                        [line.crop for line in line_group],
                        [line.polygon for line in line_group],
                    )
                    for line_group in line_groups
                ]
                crops, polygons = self.img_poly_transform(paragraph_equivalent_pairs)
        else:
            polygons = [line.polygon for line in lines]
            crops = [line.crop for line in lines]

        if self.pure_image_transform:
            crops = self.pure_image_transform.transform_strokes(crops)

        if len(polygons) <= 1:
            min_x, min_y, max_x, max_y = get_union_rect(polygons)
            origins = [(min_x, min_y)]
        else:
            rectangles = shapely.bounds(polygons)
            min_x, min_y, max_x, max_y = union_rect_from_bounds(rectangles)
            origins = rectangles[:, :2].tolist()

        x0 = int(min_x) - self._margins.left
        xf = int(max_x) + 1 + self._margins.right
        y0 = int(min_y) - self._margins.top
        yf = int(max_y) + 1 + self._margins.bottom
        if not self.tight_layout:
            bg_h, bg_w = image_dimensions
            x0, xf = min(0, x0), max(bg_w, xf)
            y0, yf = min(0, y0), max(bg_h, yf)

        canvas = crop_or_resize(
            np.asarray(background),
            x0,
            xf,
            y0,
            yf,
            can_crop=self.tight_layout,
            copy=True,
        )

        if self.pure_image_transform is not None:
            canvas = self.pure_image_transform.transform_background(canvas)

        canvas_h, canvas_w = canvas.shape[:2]
        for stroke_img, (poly_x0, poly_y0) in zip(crops, origins, strict=True):
            paste_x = int(poly_x0 - x0)
            paste_y = int(poly_y0 - y0)
            sh, sw = stroke_img.shape[:2]

            dst_x0 = max(0, paste_x)
            dst_y0 = max(0, paste_y)
            dst_x1 = min(canvas_w, paste_x + sw)
            dst_y1 = min(canvas_h, paste_y + sh)

            if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
                continue

            stroke_crop = stroke_img[
                dst_y0 - paste_y : dst_y1 - paste_y,
                dst_x0 - paste_x : dst_x1 - paste_x,
            ]
            self._subtract_stroke(canvas[dst_y0:dst_y1, dst_x0:dst_x1], stroke_crop)

        if self.pure_image_transform is not None:
            canvas = self.pure_image_transform.transform_global_image(canvas)

        overlay = self.overlay_mbr or self.overlay_polygons
        if overlay or (self.refit_polygons and return_polygons):
            refitted = self._translate_polygons(polygons, -x0, -y0)
            if self.refit_polygons:
                polygons = refitted
            if overlay:
                canvas = self._line_overlay(
                    refitted_polygons=refitted,
                    manuscript=canvas,
                    overlay_polygons=self.overlay_polygons,
                    overlay_mbr=self.overlay_mbr,
                )

        return canvas, polygons if return_polygons else []

    @staticmethod
    def _translate_polygons(
        polygons: list[Polygon], xoff: int, yoff: int
    ) -> list[Polygon]:
        if len(polygons) <= 1 or shapely.has_z(polygons).any():
            return [translate(polygon, xoff, yoff) for polygon in polygons]

        def shift(coords: np.ndarray) -> np.ndarray:
            x, y = coords.T
            # Keep the operation order used by shapely.affinity.translate.
            return np.stack((1.0 * x + 0.0 * y + xoff, 0.0 * x + 1.0 * y + yoff)).T

        return shapely.transform(polygons, shift).tolist()

    @staticmethod
    def _subtract_stroke(canvas: np.ndarray, stroke: np.ndarray) -> None:
        """Subtract visible ink in place with the existing saturation/alpha rules."""
        if stroke.ndim == 2:
            if stroke.dtype == np.uint8 and canvas.dtype == np.uint8:
                cv2.subtract(canvas, stroke, dst=canvas)
                return
            stroke = cv2.cvtColor(stroke, cv2.COLOR_GRAY2BGRA)
        elif stroke.ndim != 3 or stroke.shape[2] != 4:
            raise ValueError(
                "Transformed stroke crops must be grayscale or BGRA; "
                f"got {stroke.shape}."
            )
        uint8_pair = stroke.dtype == np.uint8 and canvas.dtype == np.uint8
        if uint8_pair:
            alpha = cv2.extractChannel(stroke, 3)
            if cv2.countNonZero(cv2.inRange(alpha, 1, 254)) == 0:
                cv2.subtract(
                    canvas, cv2.extractChannel(stroke, 0), dst=canvas, mask=alpha
                )
                return
        else:
            alpha = stroke[..., 3]
        ink = stroke[..., 0].astype(np.float32)
        alpha = alpha.astype(np.float32)
        alpha /= 255.0
        ink *= alpha
        if uint8_pair and canvas.ndim == 2:
            np.subtract(canvas, ink, out=ink)
            values = ink
        else:
            values = canvas.astype(np.float32)
            values -= ink
        np.clip(values, 0, 255, out=values)
        if uint8_pair:
            np.copyto(canvas, values, casting="unsafe")
        else:
            canvas[:] = values.astype(np.uint8)

    @staticmethod
    def _line_overlay(
        *,
        refitted_polygons: list[Polygon],
        manuscript: np.ndarray,
        overlay_polygons: bool,
        overlay_mbr: bool,
    ):
        img = cv2.cvtColor(manuscript, cv2.COLOR_GRAY2BGR)

        for polygon in refitted_polygons:
            if overlay_polygons:
                poly_pts = np.round(polygon.exterior.coords).astype(np.int32)
                cv2.polylines(
                    img, [poly_pts], isClosed=True, color=(0, 0, 255), thickness=3
                )

            if overlay_mbr:
                mbr_pts = np.round(
                    polygon.minimum_rotated_rectangle.exterior.coords
                ).astype(np.int32)
                cv2.polylines(
                    img, [mbr_pts], isClosed=True, color=(0, 255, 0), thickness=3
                )

        return img

    @staticmethod
    def _group_sorted_by_paragraph(lines: list[OCRLine]) -> list[list[OCRLine]]:
        """
        Groups lines by paragraph, assuming they are sorted by paragraph.
        """

        line_groups: list[list[OCRLine]] = []
        last_paragraph = None
        group = []

        for line in lines:
            if line.paragraph_index != last_paragraph:
                line_groups.append(group)
                group = []
            group.append(line)
            last_paragraph = line.paragraph_index

        line_groups.append(group)
        return [group for group in line_groups if group]
