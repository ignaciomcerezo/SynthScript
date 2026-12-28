# SynthScript

SynthScript builds OCR training samples from annotated document pages. It loads
PAGE-XML annotations as `OCRPage` objects, composes samples from 
line images and polygons from a PyTorch-compatible datasets with configurable 
sampling and augmentation configuration. 
It also supports rendering pages from LaTeX code and metrics for comparing LaTeX
transcriptions.

## Main components

- **Loading:** `synthscript.loading` reads and writes PAGE-XML. Interfaces for
  Label Studio and an image bucket can populate the local dataset with the required
  images and transcriptions.
- **Page model:** `synthscript.ocr_units` represents pages (groups of paragraphs),
  paragraphs (groups of lines), lines (transcription, geometry and image).
- **Datasets:** `OCRDataset` returns image and transcription samples,
  `SegmentationDataset` returns images and line polygons. Both support line
  clusters, paragraphs, and full pages through their `orders` setting.
- **Rendering and augmentation:** `CollageArtist` composes sampled lines with
  stroke, background, geometry, and image transforms. `LatexRenderer` creates an
  `OCRPage` from a supported single-page LaTeX source.
- **Metrics and training adapters:** `synthscript.metric` provides LaTeX
  canonicalization and weighted TED from an AST. `synthscript.training`
  contains helpers for vision model and YOLO segmentation/OBB training.

## Installation

Python 3.10 or newer is required. From the repository root:

```bash
python -m pip install .
```

Install the optional dependencies:

```bash
python -m pip install ".[latex]"  # resvg-py for LaTeX rendering
python -m pip install ".[yolo]"   # Ultralytics segmentation and OBB adapters
python -m pip install ".[vision]" # vision fine-tuning (Unsloth on Linux)
python -m pip install ".[label-studio]" # Label Studio conversion and SDK
python -m pip install ".[remote]" # HTTP image bucket and environment loading
python -m pip install ".[train]"  # compatibility extra: yolo + vision
python -m pip install ".[dev]"    # pytest, Ruff, and development tools
```

LaTeX rendering also requires `latex` or `xelatex` and `dvisvgm` on `PATH`.
Unsloth and its GPU dependencies retain their Linux platform conditions.
Curriculum and adapter configuration imports do not load model frameworks.
Dependency versions and platform conditions are defined
in [pyproject.toml](pyproject.toml).

## Dataset workflow

The local data layout managed by `PathBundle` is:

```text
data_in/
|---images/
|   |-- raw/
|   |-- stroke/
|   \-- background/
|
|---page/
|   \-- s0_pg123.xml
|
\---exports/
```

SynthScript uses PAGE-XML 2024-07-15 for stored annotations. A PAGE file holds
line and paragraph geometry, reading order, orientation, original transcription
and other information for one annotation. It references the raw image and the
SynthScript stroke and background images by relative paths. Coordinates are
stored as integer pixels. 
`load_pages()` can combine annotations of the same physical page and applies
transcription homogenization while loading; it does not rewrite the PAGE ground 
truth.

Once the images and PAGE files are in `data_in/`, create an OCR dataset:

```python
from synthscript.datasets import OCRDataset
from synthscript.loading import load_pages

pages = load_pages()
dataset = OCRDataset(pages, rng=420)
dataset.orders = [1, 2, "paragraph", "page"]

sample = dataset[0]
image = sample["image"]
text = sample["text"]
```

`load_pages()` uses `LineImageSplitter` to crop each PAGE line from the stroke
image. By default it solves clear pixel-level overlaps between adjacent
lines of the same paragraph: a shared component is removed from one crop only
when the other line has one "connected extension" at least 1.5 times its size and
the first line's containing component has at most 10% as much ink outside the
shared component. Smaller or ambiguous overlaps remain duplicated. This changes
the in-memory crop alpha, not the saved PAGE-XML or line polygons. 

To retain every shared pixel, pass
`line_image_splitter=LineImageSplitter(remove_shared_ink=False)` 
to`load_pages()` after importing `LineImageSplitter` from
`synthscript.shared.line_image_splitter`. 

Direct `OCRPage` construction and `load_page_xml()` keep the original
crops unless a splitter is passed explicitly.

Each `OCRLine.crop` is a KA array with shape `(height, width, 2)`. For
8-bit images, `crop[..., 0]` stores the amount of ink to subtract and
`crop[..., 1]` stores opacity from 0 to 255. The renderer subtracts
`ink * (alpha / 255)` from the paper and clips the result. The ink channel
is independent of alpha, including under transparent pixels. Custom stroke
and geometry transforms should return KA and preserve fractional opacity.
Page strokes, backgrounds and ordinary dataset images remain grayscale.

Assign `orders` before requesting samples. Integer orders select contiguous
line sequences; `"paragraph"` and `"page"` select those larger units. Sample
transforms can be added with `add_transform()` or replaced with
`set_transform()`.

## Curriculum initialization and worker refreshing

Apply the current curriculum phase before constructing a loader. Advance only
after consuming an epoch. Set `copy_transforms=True` on the curriculum to take
independent copies of its phase transforms for each dataset.

```python
import torch
from torch.utils.data import DataLoader

from synthscript.training.curriculum import Curriculum
from synthscript.training.data_loading import refresh_dataloader

if __name__ == "__main__":
    train = OCRDataset(pages, rng=420)
    curriculum = Curriculum([[1], [1, 2], ["paragraph", "page"]], copy_transforms=True)
    curriculum.apply_current(train)
    loader = DataLoader(
        train,
        batch_size=None,
        num_workers=2,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(420),
    )
    while not curriculum.is_complete():
        # start of training step
        for sample in loader:
            image, text = sample["image"], sample["text"]
        # end of training step
        curriculum.advance_epoch(train)
        loader = refresh_dataloader(loader)
```
The loader's generator must be seeded for reproducible worker runs.

`refresh_dataloader()` kills persistent workers and recreates the loader
and sampler using the updated dataset. The old loader must be replaced with its
return value after changing epochs, any change to orders, transforms, or layouts.

For YOLO segmentation, explicitly set `return_bounding_boxes=False` on both train
and validation datasets to train polygon masks, or `True` for intentional rotated
rectangle masks.
The `prepare_unsloth_formatter()` factory returns a pickleable callable for 
spawned workers, with the same vision-chat message format.

## LaTeX rendering

`LatexRenderer` is another way to construct an `OCRPage`:

```python
from synthscript.rendering.latex import LatexRenderer

page = LatexRenderer().render(r"A line with $x^2$.")
```

It supports a defined subset of prose, math, and TikZ in a single page and
raises `UnsupportedLatexError` for unsupported source constructs it detects.
The resulting page can be passed to `OCRDataset` without rerunning TeX for
each sample.

## Tests

Install `.[dev]` for the local integration/formatter test dependencies.
Implementation tests use local or synthetic objects and do not need the
annotation server or image bucket:

```bash
python -m pytest test/implementation
```

Renderer cases requiring local TeX tools or `resvg_py` are skipped when those
dependencies are unavailable.
Plain `python -m pytest` also selects `test/implementation`. Calibration tests
skip when the ignored local implementation is absent; audit tests remain opt-in.
