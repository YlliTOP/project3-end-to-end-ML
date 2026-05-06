from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class SODSample:
    image_path: Path
    mask_path: Path


def collect_samples(data_root: str | Path) -> list[SODSample]:
    data_root = Path(data_root)
    image_dir = data_root / "images"
    mask_dir = data_root / "masks"
    if not image_dir.exists() or not mask_dir.exists():
        raise FileNotFoundError(f"Expected {image_dir} and {mask_dir}")

    masks_by_stem = {p.stem: p for p in mask_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
    samples: list[SODSample] = []
    for image_path in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
        mask_path = masks_by_stem.get(image_path.stem)
        if mask_path is not None:
            samples.append(SODSample(image_path=image_path, mask_path=mask_path))

    if not samples:
        raise RuntimeError("No image/mask pairs found. Check that filenames share the same stem.")
    return samples


class SODDataset(Dataset):
    def __init__(self, samples: list[SODSample], image_size: int = 128, augment: bool = False) -> None:
        self.samples = samples
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(sample.mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"Could not read image: {sample.image_path}")
        if mask is None:
            raise RuntimeError(f"Could not read mask: {sample.mask_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image, mask = self._resize(image, mask)
        if self.augment:
            image, mask = self._augment(image, mask)

        image = image.astype(np.float32) / 255.0
        mask = (mask.astype(np.float32) / 255.0 >= 0.5).astype(np.float32)

        image_tensor = torch.from_numpy(image).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0)
        return image_tensor, mask_tensor

    def _resize(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        size = (self.image_size, self.image_size)
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        return image, mask

    def _augment(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if random.random() < 0.5:
            image = np.ascontiguousarray(np.fliplr(image))
            mask = np.ascontiguousarray(np.fliplr(mask))

        if random.random() < 0.35:
            scale = random.uniform(0.82, 1.0)
            crop_size = max(8, int(self.image_size * scale))
            y0 = random.randint(0, self.image_size - crop_size)
            x0 = random.randint(0, self.image_size - crop_size)
            image = image[y0 : y0 + crop_size, x0 : x0 + crop_size]
            mask = mask[y0 : y0 + crop_size, x0 : x0 + crop_size]
            image, mask = self._resize(image, mask)

        if random.random() < 0.4:
            factor = random.uniform(0.75, 1.25)
            image = np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)

        return image, mask


def create_dataloaders(
    data_root: str | Path,
    image_size: int = 128,
    batch_size: int = 16,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    samples = collect_samples(data_root)
    generator = torch.Generator().manual_seed(seed)
    n_total = len(samples)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)
    n_test = n_total - n_train - n_val

    base_dataset = SODDataset(samples, image_size=image_size, augment=False)
    train_subset, val_subset, test_subset = random_split(base_dataset, [n_train, n_val, n_test], generator=generator)

    train_samples = [samples[i] for i in train_subset.indices]
    val_samples = [samples[i] for i in val_subset.indices]
    test_samples = [samples[i] for i in test_subset.indices]

    train_ds = SODDataset(train_samples, image_size=image_size, augment=True)
    val_ds = SODDataset(val_samples, image_size=image_size, augment=False)
    test_ds = SODDataset(test_samples, image_size=image_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader
