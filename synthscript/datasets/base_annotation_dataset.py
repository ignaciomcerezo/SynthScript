from abc import ABC, abstractmethod
from collections.abc import Collection, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, TypeVar

import numpy as np

from synthscript.ocr_units import OCRPage
from synthscript.rendering import CollageArtist
from synthscript.transforms.image_transform_pack import (
    ImageTransform,
    ImageTransformPack,
)
from synthscript.transforms.ocr_transform_pack import OCRTransformPack
from synthscript.transforms.transforms import (
    BackgroundTransform,
    DatasetTransform,
    GlobalImageTransform,
    LineTransform,
    PageTransform,
    ParagraphTransform,
    StrokeTransform,
)

if TYPE_CHECKING:
    from torch.utils.data import Dataset
else:
    try:
        from torch.utils.data import Dataset
    except ImportError:

        class Dataset:
            """Fallback class when torch is not installed (no train)."""

            def __len__(self) -> int:
                raise NotImplementedError

            def __getitem__(self, index: int):
                raise NotImplementedError


Order = int | Literal["paragraph", "page"]
orders_type = Collection[Order]
RNGInput = np.random.Generator | int | None


def normalize_orders(orders: orders_type) -> list[Order]:
    """Validate orders and remove duplicates, retaining their first occurrence."""
    if orders is None:
        raise ValueError("New orders cannot be None.")
    normalized: list[Order] = []
    for order in orders:
        if not (
            (isinstance(order, int) and not isinstance(order, bool) and order > 0)
            or (isinstance(order, str) and order in ("paragraph", "page"))
        ):
            raise ValueError(
                f"Invalid order {order!r}. Only ints > 0, 'paragraph' and 'page' "
                "are acceptable orders."
            )
        if order not in normalized:
            normalized.append(order)
    return normalized


T = TypeVar("T", bound="BaseAnnotationDataset")


@dataclass(slots=True)
class ClusterParams:
    tight_layout: bool = True
    use_previous_page_in_context: bool = False  # TODO: implement this
    avoid_intersections: bool = True


class BaseAnnotationDataset(Dataset, ABC):
    _annotated_pages: Sequence[OCRPage] | list[OCRPage]
    _orders: list[int] | None
    _use_paragraphs: bool
    _use_full_pages: bool
    _mixed_transforms: OCRTransformPack
    _pure_image_transforms: ImageTransformPack
    _cluster_params: ClusterParams
    _renderer: CollageArtist
    _rng: np.random.Generator

    def __init__(
        self,
        pages: Sequence[OCRPage],
        *,
        rng: RNGInput = None,
        cluster_transform_params: ClusterParams | None = None,
    ) -> None:
        self._annotated_pages = pages
        self._orders = None
        self._use_paragraphs = False
        self._use_full_pages = False
        self._recalculate_size_and_sampling_params()
        self._cluster_params = (
            replace(cluster_transform_params)
            if cluster_transform_params is not None
            else ClusterParams()
        )
        self.rng = rng
        self._mixed_transforms = OCRTransformPack(
            avoid_intersections=self._cluster_params.avoid_intersections,
            rng=self.rng,
        )
        self._pure_image_transforms = ImageTransformPack(rng=self.rng)
        self._sync_renderer()

    @property
    def rng(self) -> np.random.Generator:
        return self._rng

    @rng.setter
    def rng(self, value: RNGInput) -> None:
        self._rng = self._validate_rng(value)
        self._worker_rng_key: tuple[int, int] | None = None

        if isinstance(getattr(self, "_mixed_transforms", None), OCRTransformPack):
            self._mixed_transforms.rng = self._rng
        if isinstance(
            getattr(self, "_pure_image_transforms", None), ImageTransformPack
        ):
            self._pure_image_transforms.rng = self._rng

    def _ensure_worker_rng(self) -> None:
        try:
            from torch.utils.data import get_worker_info
        except ImportError:
            return
        worker = get_worker_info()
        if worker is None:
            return
        key = (worker.id, worker.seed)
        if getattr(self, "_worker_rng_key", None) == key:
            return
        self.rng = np.random.default_rng(worker.seed)
        self._worker_rng_key = key

    @property
    def pages(self) -> list[str]:
        return [ann.page_id for ann in self._annotated_pages]

    @property
    def ids(self) -> list[str]:
        return [ann.page_id for ann in self._annotated_pages]

    @property
    def orders(self) -> list[int | Literal["paragraph", "page"]] | None:
        if self._orders is None:
            return None

        return (
            self._orders
            + ["paragraph"] * self._use_paragraphs
            + ["page"] * self._use_full_pages
        )

    @property
    def cluster_params(self) -> ClusterParams:
        return self._cluster_params

    @cluster_params.setter
    def cluster_params(self, value: ClusterParams) -> None:
        self._cluster_params = value
        self._mixed_transforms.avoid_intersections = value.avoid_intersections
        self._sync_renderer()

    @property
    def renderer(self) -> CollageArtist:
        return self._renderer

    def _sync_renderer(self) -> None:
        """Updates the dataset renderer aligned with the current configuration"""
        if hasattr(self, "_renderer"):
            self._renderer.tight_layout = self.cluster_params.tight_layout
            self._renderer.img_poly_transform = self._mixed_transforms
            self._renderer.pure_image_transform = self._pure_image_transforms

        else:
            self._renderer = CollageArtist(
                tight_layout=self.cluster_params.tight_layout,
                margins=0,
                mixed_transforms=self._mixed_transforms,
                pure_image_transforms=self._pure_image_transforms,
                overlay_polygons=False,
                overlay_mbr=False,
            )

    @orders.setter
    def orders(
        self,
        value: (
            Sequence[int | Literal["paragraph", "page"]]
            | list[int | Literal["paragraph", "page"]]
        ),
    ):
        self._update_orders(value)

    def _update_orders(
        self,
        new_orders: Collection[int | Literal["paragraph", "page"]],
    ):
        new_orders = normalize_orders(new_orders)

        pseudo_old_orders: set[int | Literal["paragraph", "page"]] = (
            set() if self._orders is None else set(self._orders)
        )

        if self._use_paragraphs:
            pseudo_old_orders.add("paragraph")
        if self._use_full_pages:
            pseudo_old_orders.add("page")

        is_initial_update = self._orders is None
        orders_changed = is_initial_update or set(new_orders) != pseudo_old_orders

        if orders_changed:
            self._orders = [x for x in new_orders if isinstance(x, int)]
            self._use_paragraphs = "paragraph" in new_orders
            self._use_full_pages = "page" in new_orders

        if orders_changed or is_initial_update:
            self._recalculate_size_and_sampling_params()

    def update_stage(
        self,
        new_orders: list[int],
    ):
        self._update_orders(new_orders)

    @staticmethod
    def _is_single_paragraph_page(ann: OCRPage) -> bool:
        """
        Whether the page consists of exactly one paragraph.

        Such a page represents the same set of lines whether it is sampled
        as a paragraph or as a complete page.
        """
        return len(ann.paragraphs) == 1

    def _page_is_additional_sample(self, ann: OCRPage) -> bool:
        """
        Whether the complete-page sample should be counted separately.

        If a page has exactly one paragraph and both paragraph and page
        sampling are enabled, the paragraph and page refer to the exact
        same sample and must therefore only be counted once.
        """
        return self._use_full_pages and not (
            self._use_paragraphs and self._is_single_paragraph_page(ann)
        )

    def _recalculate_size_and_sampling_params(self):
        if self._orders is None:
            self._size = 0
            self._page_sample_counts = []
            self._page_prefix_sums = np.array([], dtype=np.int64)
            self._par_prefix_sums = []
            return

        page_sample_counts: list[int] = []
        par_prefix_sums: list[np.ndarray] = []
        page_prefix_sums: list[int] = []
        running_total: int = 0

        for ann in self._annotated_pages:
            par_counts: list[int] = []

            for par in ann.paragraphs:
                par_len = len(par)

                # Number of valid sliding windows of each integer order,
                # plus one sample if paragraph sampling is enabled.
                ell = sum(max(0, par_len - order + 1) for order in self._orders) + int(
                    self._use_paragraphs
                )

                par_counts.append(ell)

            page_par_samples = sum(par_counts)

            # A single-paragraph page is already represented by its paragraph
            # sample when both paragraph and page sampling are enabled.
            page_is_additional_sample = self._page_is_additional_sample(ann)

            page_total_samples = page_par_samples + int(page_is_additional_sample)

            par_prefix_sums.append(np.cumsum(par_counts, dtype=np.int64))
            page_sample_counts.append(page_total_samples)

            running_total += page_total_samples
            page_prefix_sums.append(running_total)

        self._size = running_total
        self._page_sample_counts = page_sample_counts
        self._page_prefix_sums = np.array(
            page_prefix_sums,
            dtype=np.int64,
        )
        self._par_prefix_sums = par_prefix_sums

    def __len__(self) -> int:
        return self._size

    def _gets_ann_ids_order_and_identifier(
        self, index: int
    ) -> tuple[
        OCRPage,
        Sequence[str],
        int | Literal["paragraph", "page"],
        str,
    ]:
        """
        Chooses an annotation instance and specific lines according to the
        available orders.

        Each sample is chosen uniformly.

        When a page contains exactly one paragraph and both paragraph and
        page sampling are enabled, that page contributes only one sample.
        The sample is represented as the paragraph sample because its line
        IDs are identical to those of the complete page.
        """
        if self._orders is None:
            raise RuntimeError(
                "Dataset orders have not been set. Assign dataset.orders before "
                "requesting items."
            )

        if index < 0 or index >= self._size:
            raise IndexError(
                f"Index {index} out of bounds for dataset of size {self._size}"
            )

        self._ensure_worker_rng()

        page_idx = int(
            np.searchsorted(
                self._page_prefix_sums,
                index,
                side="right",
            )
        )

        page_offset = int(self._page_prefix_sums[page_idx - 1]) if page_idx > 0 else 0

        rel_idx = index - page_offset

        ann: OCRPage = self._annotated_pages[page_idx]

        # A page sample only occupies its own index when it was actually
        # counted as an additional sample.
        page_is_additional_sample = self._page_is_additional_sample(ann)

        if (
            page_is_additional_sample
            and rel_idx == self._page_sample_counts[page_idx] - 1
        ):
            selected_line_ids = list(ann.lines.keys())
            order = "page"
            identifier = f"pg{page_idx}"

        else:
            par_prefix = self._par_prefix_sums[page_idx]

            par_idx = int(
                np.searchsorted(
                    par_prefix,
                    rel_idx,
                    side="right",
                )
            )

            par_offset = int(par_prefix[par_idx - 1]) if par_idx > 0 else 0

            item_idx = rel_idx - par_offset

            paragraph = ann.paragraphs[par_idx]
            line_ids = paragraph.line_ids
            num_lines = len(line_ids)

            curr = item_idx
            selected_line_ids: list[str] | None = None

            for order in self._orders:
                n_windows: int = max(0, num_lines - order + 1)

                if curr < n_windows:
                    start_line = curr

                    selected_line_ids = line_ids[start_line : start_line + order]

                    identifier = f"pg{page_idx}par{par_idx}L{start_line}"
                    if order > 1:
                        identifier += f"-{start_line + order - 1}"
                    break

                curr -= n_windows

            if selected_line_ids is None and self._use_paragraphs:
                selected_line_ids = line_ids
                order = "paragraph"
                identifier = f"pg{page_idx}par{par_idx}"

            if selected_line_ids is None:
                raise RuntimeError(f"Failed to resolve sample target for index {index}")

        return ann, selected_line_ids, order, identifier

    @property
    def mixed_transforms(self) -> OCRTransformPack | None:
        if self._mixed_transforms is None or self._mixed_transforms.is_identity:
            return None
        else:
            return self._mixed_transforms

    @property
    def pure_image_transforms(self) -> ImageTransformPack | None:
        if (
            self._pure_image_transforms is None
            or self._pure_image_transforms.is_identity
        ):
            return None
        return self._pure_image_transforms

    def add_transform(
        self,
        transform: DatasetTransform | None,
        *,
        copy_transform: bool = False,
    ) -> None:
        """Append a transform; copy it to isolate its mutable parameters and RNG."""
        if copy_transform:
            transform = deepcopy(transform)
        if isinstance(transform, ImageTransform):
            self._pure_image_transforms.add_transform(transform)
        elif transform is not None:
            self._mixed_transforms.add_transform(transform)

    def set_transform(
        self,
        *transforms: DatasetTransform | None,
        copy_transforms: bool = False,
    ) -> None:
        """Replace sample transforms, optionally taking independent copies."""
        for transform in transforms:
            if transform is not None and not isinstance(
                transform,
                (
                    LineTransform,
                    ParagraphTransform,
                    PageTransform,
                    StrokeTransform,
                    BackgroundTransform,
                    GlobalImageTransform,
                ),
            ):
                raise ValueError(f"Unsupported transform type {type(transform)}")
        transform: DatasetTransform | None
        if copy_transforms:
            transforms = deepcopy(transforms)
        self._mixed_transforms = OCRTransformPack(
            avoid_intersections=self.cluster_params.avoid_intersections,
            rng=self.rng,
        )
        self._pure_image_transforms = ImageTransformPack(rng=self.rng)
        for transform in transforms:
            self.add_transform(transform)

        self._sync_renderer()

    @staticmethod
    def samples_in_annotation(
        ann: OCRPage,
        orders: Collection[int | Literal["paragraph", "page"]],
    ):
        orders = normalize_orders(orders)
        use_paragraphs = "paragraph" in orders
        use_full_pages = "page" in orders

        paragraph_samples = sum(
            max(0, len(paragraph) - order + 1)
            for paragraph in ann.paragraphs
            for order in orders
            if isinstance(order, int)
        )

        paragraph_samples += len(ann.paragraphs) if use_paragraphs else 0

        # If the page consists of exactly one paragraph and both sampling
        # modes are enabled, the page and paragraph are the same sample.
        page_samples = int(
            use_full_pages
            and not (
                use_paragraphs and BaseAnnotationDataset._is_single_paragraph_page(ann)
            )
        )

        return paragraph_samples + page_samples

    @staticmethod
    def montecarlo_ann_split(
        annotations: list[OCRPage],
        p,
        orders: Collection[int | Literal["paragraph", "page"]],
        rng: np.random.Generator,
        n_trials: int = 1000,
    ) -> tuple[list[OCRPage], list[OCRPage]]:

        weights = [
            (
                i,
                BaseAnnotationDataset.samples_in_annotation(
                    ann,
                    orders,
                ),
            )
            for i, ann in enumerate(annotations)
        ]

        total_samples = sum(weight for _, weight in weights)

        if total_samples == 0:
            raise ValueError("Total number of samples is zero.")

        if not 0 <= p <= 1:
            raise ValueError(f"p must be between 0 and 1, got {p}")

        target_a = total_samples * p

        best_error = float("inf")
        best_pages: set[int] = set()

        for _ in range(n_trials):
            candidate_pages = {i for i, _ in weights if rng.uniform(0, 1) < p}

            candidate_samples = sum(
                weight for i, weight in weights if i in candidate_pages
            )

            error = abs(candidate_samples - target_a)

            if error < best_error:
                best_error = error
                best_pages = candidate_pages

                # Exact match, so there is no reason to keep searching.
                if error == 0:
                    break

        train_annotations = [
            annotations[i] for i in range(len(annotations)) if i in best_pages
        ]

        test_annotations = [
            annotations[i] for i in range(len(annotations)) if i not in best_pages
        ]

        return train_annotations, test_annotations

    @staticmethod
    def _validate_rng(
        rng: np.random.Generator | int | None, variable_name: str = "RNG"
    ) -> np.random.Generator:

        if isinstance(rng, np.random.Generator):
            return rng
        elif isinstance(rng, int):
            return np.random.default_rng(rng)
        elif rng is None:
            return np.random.default_rng()
        else:
            raise ValueError(f"rng_a must be a Genertor, an int or None, got {rng}")

    @classmethod
    def from_split(
        cls: type[T],
        *groups_of_annotations: list[OCRPage],
        p: float,
        orders_to_split_with: list[int | Literal["page", "paragraph"]],
        rng_a: np.random.Generator | int | None = None,
        rng_b: np.random.Generator | int | None = None,
        n_trials: int | None = None,
    ) -> tuple[T, T]:
        """
        Generates two datasets (paradigmatically train and test) from
        various groups of AnnotatedPages.

        This could be used to generate splits that are balanced in
        difficulty, passing groups of annotations that differ in difficulty,
        or in any other characteristic, to get splits homogeneous in that
        characteristic.

        The split is done taking the number of samples in each annotation
        considering only samples that are of order orders_to_split_with.

        Example:

            ann_group_1 = [...]
            ann_group_2 = [...]
            ann_group_3 = [...]

            train, test = OCRDataset.from_split(
                ann_group_1,
                ann_group_2,
                ann_group_3,
                p=0.95,
                orders_to_split_with=[1],
            )

            train.orders = [1, 2, 3, 4, 5]
            test.orders = [1, 2, 3, 4, 5]

        This produces a split that has approximately 0.95 of groups 1, 2,
        and 3 in train, with the remaining annotations in test.
        """

        train = []
        test = []

        rng_a = cls._validate_rng(rng_a)  # used in the stochastic monte carlo split

        for annotations in groups_of_annotations:
            train_i, test_i = cls.montecarlo_ann_split(
                annotations,
                p,
                orders=(orders_to_split_with),
                rng=rng_a,
                n_trials=1000 if n_trials is None else n_trials,
            )

            train += train_i
            test += test_i

        return (
            cls(train, rng=rng_b),
            cls(test, rng=rng_b),
        )

    @abstractmethod
    def __getitem__(self, index: int):
        raise NotImplementedError
