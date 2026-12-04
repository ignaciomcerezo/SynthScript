import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    DistributedSampler,
    SequentialSampler,
)

from synthscript.datasets import LayoutOCRDataset, OCRDataset, SegmentationDataset
from synthscript.shared.parameters import UniformDistribution
from synthscript.training.curriculum import Curriculum
from synthscript.training.data_loading import refresh_dataloader
from synthscript.training.unsloth.make_formatter import prepare_unsloth_formatter
from synthscript.transforms.image.page_grain import PageGrain
from test.implementation.object_mothers import make_page, make_two_line_page


def _close_workers(loader):
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        iterator._shutdown_workers()
        loader._iterator = None


@pytest.mark.parametrize(
    "dataset_type", [OCRDataset, SegmentationDataset, LayoutOCRDataset]
)
def test_worker_reseeding_uses_default_generator_and_propagates(
    monkeypatch, dataset_type
):
    dataset = dataset_type(
        [make_two_line_page()], rng=np.random.Generator(np.random.Philox(123))
    )
    dataset.orders = [1]
    dataset.set_transform(PageGrain(UniformDistribution(0.01, 0.05)))
    monkeypatch.setattr(
        torch.utils.data, "get_worker_info", lambda: SimpleNamespace(id=0, seed=456)
    )
    dataset[0]
    rng = dataset.rng
    assert type(rng.bit_generator) is type(np.random.default_rng(456).bit_generator)
    transform = dataset.pure_image_transforms.stages["background"][0]
    assert transform.rng is rng
    assert transform.intensity.rng is rng
    assert transform.intensity._value.rng is rng
    if isinstance(dataset, LayoutOCRDataset):
        assert dataset.layout_generator.rng is rng
    dataset[1]
    assert dataset.rng is rng


def test_spawned_workers_get_distinct_reproducible_dataset_streams():
    runs = []
    for _ in range(2):
        page = make_page(paragraph_line_ids=[["line"]])
        dataset = OCRDataset([page, page], rng=123)
        dataset.orders = [1]
        dataset.set_transform(PageGrain(0.2))
        loader = DataLoader(
            dataset,
            batch_size=None,
            num_workers=2,
            multiprocessing_context="spawn",
            generator=torch.Generator().manual_seed(456),
        )
        runs.append([sample["image"] for sample in loader])
    assert not torch.equal(runs[0][0], runs[0][1])
    for first, second in zip(*runs, strict=True):
        assert torch.equal(first, second)


def test_refresh_kills_workers_and_applies_changes():
    page = make_two_line_page()
    dataset = OCRDataset([page, page], rng=123)
    curriculum = Curriculum(
        [[1], ["page"]], transforms_per_phase=[[PageGrain(0.2)], []]
    )
    curriculum.apply_current(dataset)
    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=2,
        persistent_workers=True,
        multiprocessing_context="spawn",
        generator=torch.Generator().manual_seed(456),
        prefetch_factor=1,
    )
    try:
        first = list(loader)
        assert len(first) == 4
        assert all(bool((sample["image"] != 255).any()) for sample in first)
        old_workers = list(loader._iterator._workers)
        curriculum.advance_epoch(dataset)
        original = loader
        loader = refresh_dataloader(loader)
        assert original._iterator is None
        assert all(not worker.is_alive() for worker in old_workers)
        assert loader.generator is original.generator
        assert loader.prefetch_factor == 1
        second = list(loader)
        assert len(second) == 2
        assert all(sample["order"] == "page" for sample in second)
        assert all(bool((sample["image"] == 255).all()) for sample in second)
    finally:
        _close_workers(loader)


def test_refresh_recalculates_counts_but_keeps_epoch():
    dataset = OCRDataset([make_two_line_page()] * 3)
    dataset.orders = [1]
    sampler = DistributedSampler(dataset, num_replicas=2, rank=1, seed=42)
    sampler.set_epoch(7)
    loader = DataLoader(dataset, batch_size=2, sampler=sampler)
    assert len(loader.sampler) == 3
    dataset.orders = ["page"]
    refreshed = refresh_dataloader(loader)
    assert len(refreshed.sampler) == 2
    assert refreshed.sampler.epoch == 7
    assert refreshed.sampler.rank == 1
    assert refreshed.sampler.seed == 42


def test_refresh_preserves_rng_sampler_and_batches():
    dataset = OCRDataset([make_two_line_page()] * 3)
    dataset.orders = [1]
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(42),
    )
    dataset.orders = ["page"]
    refreshed = refresh_dataloader(loader)
    assert len(refreshed) == 1
    assert refreshed.drop_last is True
    assert refreshed.sampler.generator is loader.sampler.generator
    batched = DataLoader(
        dataset, batch_sampler=BatchSampler(SequentialSampler(dataset), 2, False)
    )
    refreshed = refresh_dataloader(batched)
    assert refreshed.batch_size is None
    assert refreshed.batch_sampler.batch_size == 2
    assert len(refreshed) == 2


def test_refresh_rejects_custom_loader():
    class CustomLoader(DataLoader):
        pass

    with pytest.raises(TypeError, match="backend"):
        refresh_dataloader(CustomLoader(OCRDataset([])))


def test_formatter_and_dataset_pickle():
    dataset = OCRDataset([make_two_line_page()])
    dataset.orders = [1]
    dataset.formatter = prepare_unsloth_formatter("Transcribe this page.")
    restored = pickle.loads(pickle.dumps(dataset))
    sample = restored[0]
    user, assistant = sample["messages"]
    assert user["content"][0] == {"type": "text", "text": "Transcribe this page."}
    image = user["content"][1]["image"]
    assert isinstance(image, Image.Image)
    np.testing.assert_array_equal(
        np.asarray(image), dataset.getitem_no_formatter(0)["image"]
    )
    assert assistant["content"] == [{"type": "text", "text": "first"}]
    prepared = restored.formatter({"image": image, "text": "already PIL"})
    assert prepared["messages"][0]["content"][1]["image"] is image
