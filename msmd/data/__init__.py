from .dataset_factory import create_datasets
from .datasets import LmdbDataset

__all__ = ["LmdbDataset", "create_datasets", "infinite_data_loader"]


def infinite_data_loader(data_loader):
    """Iterate over fresh epochs without caching batches."""
    if len(data_loader) == 0:
        raise ValueError("The training data loader has no batches")
    while True:
        yield from data_loader
