from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def load_npz_dataset(path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    data = np.load(path)
    x = data["images"].astype(np.float32)
    y = data["labels"].astype(np.int64)

    return torch.from_numpy(x), torch.from_numpy(y)


def make_loaders(
    train_path: str | Path,
    test_path: str | Path,
    batch_size: int,
    device: torch.device,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, int]:
    x_train, y_train = load_npz_dataset(train_path)
    x_test, y_test = load_npz_dataset(test_path)

    num_classes = int(y_train.max().item()) + 1
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        TensorDataset(x_test, y_test),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, test_loader, num_classes
