"""Checks for dependency boundaries and the public configuration snapshots."""

import json
import subprocess
import sys
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from synthscript.datasets import (
    ClusterParams,
    LayoutOCRDataset,
    OCRDataset,
    SegmentationDataset,
)
from synthscript.shared.parameters import (
    DiscreteDistribution,
    NormalDistribution,
    Parameter,
    TrimmedNormalDistribution,
    UniformDistribution,
)
from synthscript.training.parameters import AdapterParameters, TransformParams
from synthscript.training.yolo._dataset_trainer import DatasetTrainerMixin
from synthscript.transforms.image import PageGrain
from synthscript.transforms.image_transform_pack import ImageTransformPack
from synthscript.transforms.line import LinewiseHorizontalStretch
from synthscript.transforms.ocr_transform_pack import OCRTransformPack
from test.implementation.object_mothers import make_two_line_page


def test_core_and_configuration_import_without_optional_services():
    code = """
import importlib.abc
import sys

class NoOptionalImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = {"unsloth", "ultralytics", "transformers", "label_studio_sdk",
                   "pydantic", "requests", "dotenv", "PIL", "torchvision"}
        if fullname.split(".")[0] in blocked:
            raise AssertionError(f"Unexpected optional import: {fullname}")

sys.meta_path.insert(0, NoOptionalImports())
from synthscript.datasets import OCRDataset, SegmentationDataset, LayoutOCRDataset
from synthscript.loading import load_pages, load_page_xml, ImageSeparationInterface
from synthscript.training import Curriculum
from synthscript.training.parameters import AdapterParameters, TransformParams
from synthscript.loading import external_interfaces
assert "LabelStudioInterface" in dir(external_interfaces)
assert AdapterParameters(model="example").to_dict()["model"] == "example"
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_adapter_loads_unsloth_only_when_executed(monkeypatch):
    calls = []

    def get_peft_model(**kwargs):
        calls.append(kwargs)
        return "adapted"

    monkeypatch.setitem(
        sys.modules,
        "unsloth",
        SimpleNamespace(
            FastVisionModel=SimpleNamespace(get_peft_model=get_peft_model),
        ),
    )
    params = AdapterParameters(model="base", r=16)
    assert params.get_adapted_model() == "adapted"
    assert calls[0]["model"] == "base"
    assert calls[0]["r"] == 16


@pytest.mark.parametrize(
    "dataset_type", [OCRDataset, SegmentationDataset, LayoutOCRDataset]
)
def test_shared_initialization_keeps_independent_configuration(dataset_type):
    params = ClusterParams(tight_layout=False, avoid_intersections=False)
    dataset = dataset_type(
        [make_two_line_page()], rng=42, cluster_transform_params=params
    )
    assert dataset.orders is None
    assert len(dataset) == 0
    assert dataset.cluster_params == params
    assert dataset.cluster_params is not params
    assert dataset.mixed_transforms is None
    assert dataset.pure_image_transforms is None
    dataset.set_transform(LinewiseHorizontalStretch(1), PageGrain(0))
    assert dataset.mixed_transforms.rng is dataset.rng
    assert dataset.pure_image_transforms.rng is dataset.rng
    assert not dataset.mixed_transforms.avoid_intersections
    params.avoid_intersections = True
    assert not dataset.cluster_params.avoid_intersections
    dataset.orders = [1, 2, "paragraph", "page"]
    sample = dataset[0]
    if isinstance(dataset, OCRDataset):
        assert set(sample) == {
            "image",
            "text",
            "sindex",
            "context",
            "order",
            "id",
            "page_id",
        }
    else:
        assert isinstance(sample, tuple) and len(sample) == 2


def test_inspection_is_read_only_and_metadata_does_not_draw_random_numbers():
    rng = np.random.default_rng(123)
    expected = np.random.default_rng(123)
    transform = LinewiseHorizontalStretch(
        UniformDistribution(0.9, 1.1), probability=0.7
    )
    layout, image = OCRTransformPack(rng=rng), ImageTransformPack(rng=rng)
    layout.add_transform(transform)
    image.add_transform(PageGrain(0.02))
    stages = layout.stages
    assert stages["line"] == (transform,)
    assert layout.transforms == (transform,)
    with pytest.raises(TypeError):
        stages["line"] = ()
    with pytest.raises(TypeError):
        transform.parameters["scale_factor"] = 2
    layout.add_transform(LinewiseHorizontalStretch(1))
    assert stages["line"] == (transform,)  # stage containers are snapshots

    metadata = TransformParams.from_transform_packs(layout, image)
    assert metadata.line[0].arguments == {
        "scale_factor": {"type": "uniform", "low": 0.9, "high": 1.1},
    }
    assert metadata.line[0].probability == 0.7
    assert metadata.background[0].arguments["intensity"] == {
        "type": "constant",
        "value": 0.02,
    }
    json.dumps(asdict(metadata), allow_nan=False)
    assert rng.random() == expected.random()


@pytest.mark.parametrize(
    "parameter,kind",
    [
        (Parameter(3), "constant"),
        (NormalDistribution(2, 0.1), "normal"),
        (TrimmedNormalDistribution(-1, 1), "clipped_normal"),
        (UniformDistribution(0, 2), "uniform"),
        (DiscreteDistribution([1, 2], [0.25, 0.75]), "discrete"),
    ],
)
def test_parameter_inspection_is_structured_and_does_not_sample(parameter, kind):
    parameter.rng = 42
    config = parameter.get_config()
    assert config["type"] == kind
    json.dumps(config, allow_nan=False)
    assert parameter.rng.random() == np.random.default_rng(42).random()


def test_custom_callable_configuration_is_descriptive_and_never_evaluated():
    def sample():
        raise AssertionError("Inspection must not sample parameters")

    config = Parameter(sample).get_config()
    assert config["type"] == "custom"
    assert config["value"]["type"] == "callable"
    json.dumps(config)


def test_shared_yolo_plumbing_selects_datasets_and_preserves_custom_formatters():
    class Trainer(DatasetTrainerMixin):
        def _prepare_dataset(self, dataset):
            if dataset.formatter is None:
                dataset.formatter = formatter

    def formatter(image, polygons, index):
        return image, polygons, index

    trainer = Trainer()
    with pytest.raises(RuntimeError, match="train_seg_dataset"):
        trainer.build_dataset("unused")
    train, val = SegmentationDataset([]), SegmentationDataset([])

    def custom(image, polygons, index):
        return index

    val.formatter = custom
    trainer.train_seg_dataset, trainer.val_seg_dataset = train, val
    assert trainer.get_dataset()["names"] == {0: "line"}
    assert trainer.build_dataset("unused") is train
    assert trainer.build_dataset("unused", "val") is val
    assert train.formatter is formatter
    assert val.formatter is custom
