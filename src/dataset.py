import torch
from torch.utils.data import Dataset


class IndexedDataset(Dataset):
    """Synthetic dataset where every __getitem__ returns the global index alongside data.

    This lets each rank track exactly which samples it processed, making it easy
    to verify that the DistributedSampler covers the full dataset without overlaps.
    """

    def __init__(self, n_samples: int, n_features: int, n_classes: int = 10, seed: int = 42) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.data = torch.randn(n_samples, n_features, generator=generator)
        self.labels = torch.randint(0, n_classes, (n_samples,), generator=generator)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        return self.data[idx], self.labels[idx], idx
