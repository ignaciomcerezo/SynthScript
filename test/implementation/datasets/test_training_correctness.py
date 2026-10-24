import numpy as np
import pytest

from synthscript.datasets import LayoutOCRDataset, OCRDataset, SegmentationDataset
from synthscript.datasets.base_annotation_dataset import BaseAnnotationDataset
from synthscript.datasets.helpers.layout_generator import LayoutGenerator
from synthscript.shared.parameters import UniformDistribution
from synthscript.transforms.image.illumination_change import IlluminationChange
from synthscript.transforms.image.ink_fade import InkFade
from synthscript.transforms.image.page_grain import PageGrain
from synthscript.transforms.line.linewise_horizontal_stretch import (
    LinewiseHorizontalStretch,
)
from synthscript.transforms.transforms import ParagraphTransform
from test.implementation.object_mothers import make_two_line_page


@pytest.mark.parametrize(
    "dataset_type", [OCRDataset, SegmentationDataset, LayoutOCRDataset]
)
def test_orders_keep_deterministic_enumeration_and_normalize_duplicates(dataset_type):
    page = make_two_line_page()
    dataset = dataset_type([page], rng=42)
    dataset.orders = [1, 1, 2, "paragraph", "page", "page"]
    targets = [
        dataset._gets_ann_ids_order_and_identifier(i)[1:] for i in range(len(dataset))
    ]
    assert [(list(ids), order) for ids, order, _ in targets] == [
        (["first"], 1),
        (["second"], 1),
        (["first", "second"], 2),
        (["first", "second"], "paragraph"),
    ]
    assert (
        len(dataset)
        == BaseAnnotationDataset.samples_in_annotation(
            page, [1, 1, 2, "paragraph", "page"]
        )
        == 4
    )
    assert [identifier for _, _, identifier in targets] == [
        "pg0par0L0",
        "pg0par0L1",
        "pg0par0L0-1",
        "pg0par0",
    ]
    prefix_sums = dataset._page_prefix_sums
    dataset.orders = ["page", "paragraph", 2, 1]
    assert dataset._page_prefix_sums is prefix_sums
    assert targets == [
        dataset._gets_ann_ids_order_and_identifier(i)[1:] for i in range(len(dataset))
    ]


@pytest.mark.parametrize(
    "bad_order", [True, False, None, 0, -1, 1.0, "line", [], object()]
)
def test_invalid_orders_fail_without_changing_dataset(bad_order):
    dataset = OCRDataset([make_two_line_page()])
    dataset.orders = [1]
    with pytest.raises(ValueError, match="Invalid order"):
        dataset.orders = [bad_order]
    assert dataset.orders == [1]
    assert len(dataset) == 2
    with pytest.raises(ValueError, match="Invalid order"):
        BaseAnnotationDataset.samples_in_annotation(make_two_line_page(), [bad_order])


@pytest.mark.parametrize(
    "dataset_type", [OCRDataset, SegmentationDataset, LayoutOCRDataset]
)
def test_copied_transform_parameters_have_independent_dataset_rngs(dataset_type):
    page = make_two_line_page()
    template = PageGrain(UniformDistribution(0.01, 0.05))
    train = dataset_type([page], rng=42)
    validation = dataset_type([page], rng=999)
    reference = dataset_type([page], rng=42)
    for dataset in (train, validation, reference):
        dataset.orders = [1]
        dataset.set_transform(template, copy_transforms=True)
        transform = dataset._pure_image_transforms._background[0]
        assert transform is not template
        assert transform.rng is dataset.rng
        assert transform.intensity.rng is dataset.rng
        assert transform.intensity._value.rng is dataset.rng
    validation[0]
    validation[1]
    for index in (0, 1, 0):
        actual = train[index]
        expected = reference[index]
        if isinstance(actual, dict):
            actual, expected = actual["image"], expected["image"]
        else:
            actual, expected = actual[0], expected[0]
        np.testing.assert_array_equal(actual, expected)


def test_legacy_transform_identity_is_preserved_unless_copying_is_requested():
    dataset = OCRDataset([])
    shared = PageGrain(0.1)
    dataset.set_transform(shared)
    assert dataset._pure_image_transforms._background[0] is shared
    dataset.add_transform(shared, copy_transform=True)
    assert dataset._pure_image_transforms._background[1] is not shared


def test_layout_applies_stroke_and_background_transforms_without_mutating_source():
    page = make_two_line_page()
    for line in page.lines.values():
        line.crop[..., :3] = 200
    original_crops = {key: line.crop.copy() for key, line in page.lines.items()}
    generator = LayoutGenerator(rng=42)
    generator.set_transform(InkFade(0.5), PageGrain(0.2))
    assert generator.image_transforms is not None
    generated = generator.apply(page)
    assert np.any(generated.background != 255)
    assert np.all(page.background == 255)
    for key, line in generated.lines.items():
        np.testing.assert_array_equal(line.crop, InkFade(0.5)(original_crops[key]))
        np.testing.assert_array_equal(page.lines[key].crop, original_crops[key])
        assert line.crop.shape[2] == 4
    assert generated.full_transcription == page.full_transcription


def test_layout_rejects_global_transforms_atomically_but_sample_stage_accepts_them():
    generator = LayoutGenerator()
    existing = LinewiseHorizontalStretch(1.2)
    generator.set_transform(existing)
    with pytest.raises(ValueError, match=r"dataset\.set_transform"):
        generator.set_transform(PageGrain(), IlluminationChange())
    assert generator.transforms._line == [existing]
    with pytest.raises(ValueError, match="composed image"):
        generator.add_transform(IlluminationChange())
    dataset = LayoutOCRDataset([make_two_line_page()])
    dataset.orders = [1]
    dataset.set_transform(IlluminationChange())
    assert dataset[0]["image"].ndim == 2


def test_layout_image_transforms_are_visible_and_only_change_pages_on_refresh():
    dataset = LayoutOCRDataset([make_two_line_page()], rng=42)
    assert dataset.layout_image_transforms is None
    template = PageGrain(0.2)
    dataset.set_layout_transform(template, copy_transforms=True)
    assert dataset.layout_transforms is None
    assert dataset.layout_image_transforms is not None
    assert dataset.layout_image_transforms._background[0] is not template
    assert np.all(dataset._annotated_pages[0].background == 255)
    dataset.refresh_layouts()
    assert np.any(dataset._annotated_pages[0].background != 255)
    dataset.set_layout_transform()
    assert dataset.layout_image_transforms is None


def test_from_linewise_honors_explicit_probability_and_preserves_inherited_default():
    transform = LinewiseHorizontalStretch(1.2, probability=0.7)
    assert ParagraphTransform.from_linewise(transform).probability == 0.7
    assert (
        ParagraphTransform.from_linewise(transform, probability=0.2).probability == 0.2
    )
    assert ParagraphTransform.from_linewise(transform, probability=0).probability == 0
    with pytest.raises(ValueError, match="probability"):
        ParagraphTransform.from_linewise(transform, probability=2)


def test_segmentation_requires_explicit_targets_and_keeps_dataset_default():
    dataset = SegmentationDataset([make_two_line_page()])
    assert dataset.return_bounding_boxes is True
    with pytest.raises(ValueError, match="Choose segmentation targets explicitly"):
        dataset.validate_segmentation_targets()
    for boxes in (False, True):
        dataset.return_bounding_boxes = boxes
        dataset.validate_segmentation_targets()
        explicit = SegmentationDataset([], return_bounding_boxes=boxes)
        explicit.validate_segmentation_targets()
