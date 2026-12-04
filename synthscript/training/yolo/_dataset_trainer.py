from typing import Any, Literal

from synthscript.datasets.segmentation import SegmentationDataset


class DatasetTrainerMixin:
    args: Any
    train_seg_dataset: SegmentationDataset | None = None
    val_seg_dataset: SegmentationDataset | None = None

    def get_dataset(self):
        # Bypass the backend's on-disk data.yaml discovery.
        self.data = {
            "train": "train",
            "val": "val",
            "nc": 1,
            "names": {0: "line"},
            "channels": 3,
        }
        return self.data

    def build_dataset(
        self, img_path: str, mode: Literal["train", "val"] = "train", batch=None
    ):
        dataset = self.train_seg_dataset if mode == "train" else self.val_seg_dataset
        if dataset is None:
            raise RuntimeError(
                f"trainer.{mode}_seg_dataset is not set -- assign your "
                "SegmentationDataset instances before calling .train()."
            )
        self._prepare_dataset(dataset)
        return dataset

    def _prepare_dataset(self, dataset: SegmentationDataset) -> None:
        raise NotImplementedError

    def plot_training_labels(self):
        """Synthetic labels are generated on access, so skip static label plots."""

    def final_eval(self):
        print("Skipping final_eval re-validation.")
