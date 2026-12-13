"""Grayscale / color pairs for colorization, built on the fly from the CUB photos.

No grayscale copy of the dataset is saved. Every time an image is loaded:

    color photo --crop/flip--> RGB [3, H, W] --rgb_to_lab--> L [1, H, W] + ab [2, H, W]

    input  : L shown as a gray image (3 equal channels), ImageNet-normalized for the encoder
    target : ab / AB_SCALE, in about [-1, 1], to match the decoder's tanh output
    also   : L itself, to rebuild the color image as Lab(L, predicted ab) -> RGB

Same split as classification (src/data/splits.py): the training and validation indices of
CUB_train, and the whole CUB_test, minus the 9 photos that are already grayscale. Their
target would be "no color", which would teach the model to output gray.

Usage:
    train_loader, val_loader, test_loader = get_colorization_dataloaders(batch_size=32)
    for inputs, ab, lightness in train_loader:   # [N,3,224,224], [N,2,224,224], [N,1,224,224]
        ...

Preview pairs (saves outputs/colorization/dataset_preview.png):
    python -m src.colorization.dataset --preview
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from src.colorization.color import gray_from_lightness, rgb_to_lab
from src.data.splits import SEED, SPLIT_PATH, load_split
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD, ToRGB

IMAGE_SIZE = 224
AB_SCALE = 110.0  # a and b of screen colors stay within about +-110, so ab / 110 is in [-1, 1]
TRAIN_MIN_AREA = 0.6  # random crops keep at least this fraction of the image

# Photos with no color, found by the EDA (results/eda/image_stats.csv, channel_diff < 5):
# 8 stored as single-channel "L" images, 1 stored as RGB with equal channels.
# Recompute with: python -m src.colorization.dataset --find-grayscale
GRAYSCALE_DIFF = 5
GRAYSCALE_IMAGES = {
    "train": (726, 1743, 1868, 1950, 2764),
    "test": (193, 1764, 2472, 3082),
}

PathLike = Union[str, Path]


def is_grayscale(img: Image.Image) -> bool:
    """Same rule as the EDA: on a 64x64 copy, R, G and B never differ by GRAYSCALE_DIFF or more."""
    small = np.asarray(img.convert("RGB").resize((64, 64), Image.BOX), dtype=np.int16)
    diff = max(np.abs(small[..., 0] - small[..., 1]).max(), np.abs(small[..., 1] - small[..., 2]).max())
    return bool(diff < GRAYSCALE_DIFF)


def build_rgb_transform(image_size: int = IMAGE_SIZE, train: bool = False) -> T.Compose:
    """PIL photo -> RGB tensor [3, size, size] in [0, 1].

    Not the classification letterbox: its padding has the ImageNet mean color, which the model
    would learn to paint and the metrics would score. Square crops have no padding.
    Training: random crop (60-100% of the image) + horizontal flip. No color jitter: it would
    change the target colors. Evaluation: resize the short side, center crop.
    """
    if train:
        geometry = [T.RandomResizedCrop(image_size, scale=(TRAIN_MIN_AREA, 1.0), antialias=True),
                    T.RandomHorizontalFlip(p=0.5)]
    else:
        geometry = [T.Resize(image_size, antialias=True), T.CenterCrop(image_size)]
    return T.Compose([ToRGB(), *geometry, T.ToImage(), T.ToDtype(torch.float32, scale=True)])


def lab_pair(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """RGB [3, H, W] in [0, 1] -> (encoder input [3, H, W], ab target [2, H, W], L [1, H, W])."""
    lab = rgb_to_lab(rgb)
    lightness, ab = lab[:1], lab[1:]
    gray = gray_from_lightness(lightness)  # what the grayscale photo looks like, 3 equal channels
    inputs = T.functional.normalize(gray, IMAGENET_MEAN, IMAGENET_STD)  # as the encoder was trained
    return inputs, (ab / AB_SCALE).clamp(-1.0, 1.0), lightness


class CUBColorizationDataset(Dataset):
    """CUB photos as (encoder input, ab target, L) triples."""

    def __init__(self, hf_dataset, indices, transform) -> None:
        self.hf_dataset = hf_dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.hf_dataset[int(self.indices[i])]
        return lab_pair(self.transform(sample["image"]))


def _without_grayscale(indices, split: str) -> list[int]:
    gray = set(GRAYSCALE_IMAGES[split])
    return [int(i) for i in indices if int(i) not in gray]


def get_colorization_datasets(image_size: int = IMAGE_SIZE, split_path: PathLike = SPLIT_PATH):
    """Train (random crops), validation and test datasets on the classification split."""
    from src.data.data_loader import load_cub_dataset

    train_dataset, test_dataset = load_cub_dataset()
    split = load_split(split_path)
    train_transform = build_rgb_transform(image_size, train=True)
    eval_transform = build_rgb_transform(image_size, train=False)

    train_set = CUBColorizationDataset(train_dataset, _without_grayscale(split["train"], "train"), train_transform)
    val_set = CUBColorizationDataset(train_dataset, _without_grayscale(split["val"], "train"), eval_transform)
    test_set = CUBColorizationDataset(test_dataset, _without_grayscale(range(len(test_dataset)), "test"),
                                      eval_transform)
    return train_set, val_set, test_set


def get_colorization_dataloaders(batch_size: int = 32, num_workers: int = 2, image_size: int = IMAGE_SIZE,
                                 split_path: PathLike = SPLIT_PATH, seed: int = SEED):
    """Train / validation / test DataLoaders. Only the training loader is shuffled."""
    train_set, val_set, test_set = get_colorization_datasets(image_size, split_path)
    common = {"batch_size": batch_size, "num_workers": num_workers,
              "pin_memory": torch.cuda.is_available(), "persistent_workers": num_workers > 0}
    generator = torch.Generator().manual_seed(seed)
    return (DataLoader(train_set, shuffle=True, generator=generator, **common),
            DataLoader(val_set, shuffle=False, **common),
            DataLoader(test_set, shuffle=False, **common))


def save_preview(path: PathLike, num_images: int = 6, image_size: int = IMAGE_SIZE) -> Path:
    """Figure of validation pairs: grayscale input (top) and color target rebuilt from L + ab (bottom)."""
    import matplotlib.pyplot as plt

    from src.colorization.color import lab_to_rgb

    _, val_set, _ = get_colorization_datasets(image_size)
    step = max(1, len(val_set) // num_images)  # spread over species: the split is sorted by species
    fig, axes = plt.subplots(2, num_images, figsize=(2.6 * num_images, 5.6))
    for column, index in enumerate(range(0, step * num_images, step)):
        _, ab, lightness = val_set[index]
        gray = gray_from_lightness(lightness)
        color = lab_to_rgb(torch.cat([lightness, ab * AB_SCALE]))
        for row, image in enumerate((gray, color)):
            axes[row, column].imshow(image.permute(1, 2, 0).numpy())
            axes[row, column].axis("off")
        axes[0, column].set_title(f"val #{val_set.indices[index]}", fontsize=9)
    axes[0, 0].text(-0.08, 0.5, "input (L)", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right")
    axes[1, 0].text(-0.08, 0.5, "target (L + ab)", transform=axes[1, 0].transAxes, rotation=90, va="center",
                    ha="right")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def find_grayscale_images() -> dict[str, list[int]]:
    """Scan every photo with :func:`is_grayscale` (reads all 11,788 images, about a minute)."""
    from src.data.data_loader import load_cub_dataset

    found = {}
    for name, dataset in zip(("train", "test"), load_cub_dataset()):
        found[name] = [i for i, img in enumerate(dataset["image"]) if is_grayscale(img)]
    return found


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check the colorization data.")
    parser.add_argument("--preview", action="store_true", help="save a figure of gray inputs and color targets")
    parser.add_argument("--find-grayscale", action="store_true", help="rescan the photos for grayscale ones")
    parser.add_argument("--output", default="outputs/colorization/dataset_preview.png")
    args = parser.parse_args()

    if args.find_grayscale:
        print(find_grayscale_images())
    if args.preview:
        print("Saved", save_preview(args.output))
    if not (args.find_grayscale or args.preview):
        train_loader, val_loader, test_loader = get_colorization_dataloaders(batch_size=8, num_workers=0)
        for name, loader in (("train", train_loader), ("val", val_loader), ("test", test_loader)):
            print(f"{name}: {len(loader.dataset)} images")
        inputs, ab, lightness = next(iter(train_loader))
        print("inputs", tuple(inputs.shape), f"{inputs.min():.2f} to {inputs.max():.2f}")
        print("ab    ", tuple(ab.shape), f"{ab.min():.2f} to {ab.max():.2f}")
        print("L     ", tuple(lightness.shape), f"{lightness.min():.1f} to {lightness.max():.1f}")
