from ultralytics.models.yolo.segment.train import (  # ty: ignore[unresolved-import]
    SegmentationTrainer,
)

from synthscript.datasets.segmentation.segmentation_dataset import SegmentationDataset
from synthscript.training.yolo._dataset_trainer import DatasetTrainerMixin
from synthscript.training.yolo.formatters import YOLOSegmentationFormatter


class SegmentationDatasetTrainer(DatasetTrainerMixin, SegmentationTrainer):
    """
    A `SegmentationTrainer` that pulls train/val batches from two
    `SegmentationDataset` instances instead of a YOLO-format images/labels folder
    described by a data.yaml.
    A YOLOSegmentationFormatter is assigned when dataset.formatter is None; an
    explicitly assigned formatter is preserved. For the built-in formatter,
    choose return_bounding_boxes=False for polygon masks, or explicitly True
    for rotated-rectangle masks, on both datasets before training.

    Example usage:
        trainer = SegmentationDatasetTrainer(overrides=dict(
            model="yolo11n-seg.pt",
            epochs=100, imgsz=640, batch=32, device=0, workers=4,
            lr0=0.01, patience=15,
            project="/kaggle/working/handwriting", name="line_seg_run",
            plots=False,
            overlap_mask=False,
            fliplr=0.0, flipud=0.0,
            mosaic=0.0, mixup=0.0, copy_paste=0.0,
        ))
        train.return_bounding_boxes = False  # preserve annotated polygons
        test.return_bounding_boxes = False
        trainer.train_seg_dataset = train # SegmentationDataset
        trainer.val_seg_dataset = test # SegmentationDataset
        trainer.train()
    """

    def _prepare_dataset(self, dataset: SegmentationDataset) -> None:
        if dataset.formatter is None or isinstance(
            dataset.formatter, YOLOSegmentationFormatter
        ):
            dataset.validate_segmentation_targets()
        if dataset.formatter is None:
            dataset.formatter = YOLOSegmentationFormatter(
                imgsz=self.args.imgsz,
                mask_ratio=self.args.mask_ratio,
                overlap_mask=self.args.overlap_mask,
            )
