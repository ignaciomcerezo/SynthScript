from collections.abc import Sized

from torch.utils.data import (
    BatchSampler,
    DataLoader,
    DistributedSampler,
    RandomSampler,
    SequentialSampler,
)


def refresh_dataloader(loader: DataLoader) -> DataLoader:
    """
    Return a fresh dataloader and remove the old one's persistent workers.

    It should be called between epochs, and its return value should be used
    as the new dataloader. The pytorch samplers are rebuilt so different
    shard sizes follow the (possibly changing) dataset length.
    This helper does not update a model trainer's optimizer-step accounting.
    """
    if type(loader) is not DataLoader:
        raise TypeError("Rebuild custom data loaders using their backend's API.")
    if (
        loader.batch_sampler is not None
        and type(loader.batch_sampler) is not BatchSampler
    ):
        raise TypeError("Rebuild custom batch samplers before refreshing their loader.")

    old_sampler = loader.sampler
    dataset = loader.dataset
    if not isinstance(dataset, Sized):
        raise TypeError("Only map-style datasets with a length can be refreshed.")
    if type(old_sampler) not in (SequentialSampler, RandomSampler, DistributedSampler):
        raise TypeError("Rebuild custom samplers before refreshing their loader.")
    if isinstance(old_sampler, SequentialSampler):
        sampler = SequentialSampler(dataset)
    elif isinstance(old_sampler, RandomSampler):
        sampler = RandomSampler(
            dataset,
            replacement=old_sampler.replacement,
            num_samples=old_sampler._num_samples,
            generator=old_sampler.generator,
        )
    elif isinstance(old_sampler, DistributedSampler):
        sampler = DistributedSampler(
            dataset,
            num_replicas=old_sampler.num_replicas,
            rank=old_sampler.rank,
            shuffle=old_sampler.shuffle,
            seed=old_sampler.seed,
            drop_last=old_sampler.drop_last,
        )
        sampler.set_epoch(old_sampler.epoch)
    batch_sampler = None
    if loader.batch_size is None and loader.batch_sampler is not None:
        batch_sampler = BatchSampler(
            sampler, loader.batch_sampler.batch_size, loader.batch_sampler.drop_last
        )
    refreshed = DataLoader(
        dataset,
        batch_size=loader.batch_size if batch_sampler is None else 1,
        sampler=sampler if batch_sampler is None else None,
        batch_sampler=batch_sampler,
        drop_last=loader.drop_last if batch_sampler is None else False,
        num_workers=loader.num_workers,
        collate_fn=loader.collate_fn,
        pin_memory=loader.pin_memory,
        timeout=loader.timeout,
        worker_init_fn=loader.worker_init_fn,
        multiprocessing_context=loader.multiprocessing_context,
        generator=loader.generator,
        prefetch_factor=loader.prefetch_factor,
        persistent_workers=loader.persistent_workers,
        pin_memory_device=loader.pin_memory_device,
        in_order=loader.in_order,
    )
    # there is no public shutdown method for persistent workers.
    # after validation and reconstruction, this is needed
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        iterator._shutdown_workers()
        loader._iterator = None
    return refreshed
