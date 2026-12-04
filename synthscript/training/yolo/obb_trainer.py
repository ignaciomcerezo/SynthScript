from ultralytics.models.yolo.obb.train import (  # ty: ignore[unresolved-import]
    OBBTrainer,
)

from synthscript.datasets.segmentation.segmentation_dataset import SegmentationDataset
from synthscript.training.yolo._dataset_trainer import DatasetTrainerMixin
from synthscript.training.yolo.formatters import YOLOOBBFormatter


class OBBDatasetTrainer(DatasetTrainerMixin, OBBTrainer):
    """Train Ultralytics OBB models directly from SegmentationDataset instances.

    Polygons are converted to minimum rotated rectangles, so datasets with either
    value of return_bounding_boxes can be used. Configure each dataset's orders
    and transforms before training; augmentation is provided by those datasets.
    A YOLOOBBFormatter is assigned when dataset.formatter is None; an explicitly
    assigned formatter is preserved.

    Example usage:
        trainer = OBBDatasetTrainer(overrides=dict(
            model="yolo11n-obb.pt",
            epochs=100, imgsz=640, batch=32, device=0, workers=4,
            project="/kaggle/working/handwriting", name="line_obb_run",
            plots=False,
        ))
        trainer.train_seg_dataset = train  # SegmentationDataset
        trainer.val_seg_dataset = test  # SegmentationDataset
        trainer.train()
    """

    def _prepare_dataset(self, dataset: SegmentationDataset) -> None:
        if dataset.formatter is None:
            dataset.formatter = YOLOOBBFormatter(imgsz=self.args.imgsz)
