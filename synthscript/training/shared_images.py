from collections.abc import Sequence

import numpy as np
import torch

from synthscript.ocr_units import OCRPage


def _restore(
    pool: torch.Tensor,
    start: int,
    shape: tuple[int, ...],
) -> np.ndarray:
    size = int(np.prod(shape))

    view = pool[start : start + size].numpy().reshape(shape)

    image = view.view(_SharedImage)
    image._location = (pool, start, shape)
    image.setflags(write=False)

    return image


class _SharedImage(np.ndarray):
    def __reduce_ex__(self, protocol):
        location = getattr(self, "_location", None)

        if location is None:
            return super().__reduce_ex__(protocol)

        return _restore, location

    def __deepcopy__(self, memo):
        return np.array(self, copy=True)


def _pack(fields: list[tuple[object, str]]) -> None:
    total = sum(getattr(obj, key).size for obj, key in fields)

    pool = torch.empty(
        total,
        dtype=torch.uint8,
    ).share_memory_()

    start = 0

    for obj, key in fields:
        src = getattr(obj, key)
        end = start + src.size

        destination = pool[start:end].numpy().reshape(src.shape)

        destination[:] = src

        setattr(
            obj,
            key,
            _restore(pool, start, src.shape),
        )

        start = end


# TODO: implement sharing in LayoutOCRDataset: after refreshing we need to share
# the new modified versions.
def share_page_images(
    pages: Sequence[OCRPage],
    chunk_bytes: int = 2**26,  # 64 MB
) -> None:
    fields: list[tuple[object, str]] = []
    used = 0
    seen: set[int] = set()

    for page in pages:
        if id(page) in seen:
            continue

        seen.add(id(page))

        items: list[tuple[object, str]] = [(page, "background")]

        items.extend((line, "crop") for line in page.lines.values())

        for obj, key in items:
            src = getattr(obj, key)

            if getattr(src, "_location", None) is not None:
                continue

            if src.ndim != 2 or src.dtype != np.uint8:
                raise ValueError("Expected 2D uint8 grayscale images.")

            if fields and used + src.nbytes > chunk_bytes:
                _pack(fields)
                fields = []
                used = 0

            fields.append((obj, key))
            used += src.nbytes

    if fields:
        _pack(fields)
