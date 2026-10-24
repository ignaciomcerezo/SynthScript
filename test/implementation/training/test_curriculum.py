import numpy as np
import pytest

from synthscript.datasets import LayoutOCRDataset, OCRDataset, SegmentationDataset
from synthscript.training.curriculum import Curriculum
from synthscript.transforms.image.page_grain import PageGrain
from test.implementation.object_mothers import make_two_line_page


@pytest.mark.parametrize(
    "dataset_type", [OCRDataset, SegmentationDataset, LayoutOCRDataset]
)
def test_apply_current_does_not_skip_first_phase_or_consume_epochs(dataset_type):
    dataset = dataset_type([make_two_line_page()], rng=42)
    curriculum = Curriculum(
        [[1], ["page"]],
        epochs_per_phase=[2, 1],
        transforms_per_phase=[[PageGrain(0.2)], []],
    )
    assert dataset.orders is None
    curriculum.apply_current(dataset)
    assert dataset.orders == [1]
    assert len(dataset) == 2
    assert curriculum.remaining_epochs == 3
    first = dataset[0]
    image = first["image"] if isinstance(first, dict) else first[0]
    assert np.any(image != 255)
    curriculum.apply_current(dataset)
    assert curriculum.remaining_epochs == 3
    curriculum.advance_epoch(dataset)
    assert dataset.orders == [1]
    assert curriculum.remaining_phase_epochs == 1
    curriculum.advance_epoch(dataset)
    assert dataset.orders == ["page"]
    assert len(dataset) == 1
    last = dataset[0]
    image = last["image"] if isinstance(last, dict) else last[0]
    assert np.all(image == 255)
    curriculum.advance_epoch(dataset)
    assert curriculum.is_complete()
    assert curriculum.remaining_epochs == 0
    with pytest.raises(RuntimeError, match="completed curriculum"):
        curriculum.apply_current(dataset)


def test_transform_only_phase_change_and_independent_runtime_instances():
    template = PageGrain(0.2)
    curriculum = Curriculum(
        [[1], [1]], transforms_per_phase=[[template], []], copy_transforms=True
    )
    train = OCRDataset([make_two_line_page()], rng=42)
    validation = OCRDataset([make_two_line_page()], rng=99)
    curriculum.apply_current(train)
    curriculum.apply_current(validation)
    train_transform = train._pure_image_transforms._background[0]
    validation_transform = validation._pure_image_transforms._background[0]
    assert train_transform is not validation_transform
    assert train_transform is not template
    assert train_transform.rng is train.rng
    assert validation_transform.rng is validation.rng
    prefix_sums = train._page_prefix_sums
    curriculum.advance_phase(train)
    assert train._page_prefix_sums is prefix_sums
    assert train.pure_image_transforms is None
    assert validation.pure_image_transforms is not None


def test_legacy_curriculum_preserves_supplied_transform_identity():
    template = PageGrain(0.2)
    dataset = OCRDataset([])
    curriculum = Curriculum([[1], [1]], transforms_per_phase=[template])
    curriculum.apply_current(dataset)
    assert dataset._pure_image_transforms._background[0] is template
    curriculum.advance_epoch(dataset)
    assert dataset._pure_image_transforms._background[0] is template


@pytest.mark.parametrize("bad_order", [True, None, 0, 1.5, "line"])
def test_curriculum_uses_dataset_order_validation(bad_order):
    with pytest.raises(ValueError, match="valid orders"):
        Curriculum([[bad_order]])


def test_duplicate_phase_orders_and_completed_empty_curriculum():
    curriculum = Curriculum([[1, 1, "page", "page"]])
    assert curriculum.current_phase == [1, "page"]
    empty = Curriculum([])
    assert empty.is_complete()
    with pytest.raises(RuntimeError, match="completed curriculum"):
        empty.apply_current(OCRDataset([]))
