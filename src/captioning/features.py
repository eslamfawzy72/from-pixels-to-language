"""Step 1 of captioning: run every image once through the frozen encoder and save its features.

The encoder is frozen and in eval mode, so it gives exactly the same output for an image every
time. Computing that output once and saving it means training only runs the small decoder: each
epoch takes seconds instead of a full ResNet-50 pass over every image. The cost: no image
augmentation during caption training (the features are fixed per image).

One image becomes:

    color photo -> letterbox 224 x 224 -> ImageNet normalization     (same as Milestone 1 evaluation)
                -> frozen ResNet-50 -> layer4 [2048, 7, 7]
                -> flatten the grid -> [49, 2048], region r = row * 7 + col
                -> float16

Each of the 49 rows describes one 32 x 32-pixel patch of the image. The attention decoder weighs
them differently for every word; the plain LSTM averages them into one 2048-vector.

Files (one per split) in outputs/captioning/features/:
    train.pt  5,091 images (Milestone 1 training split)  ~1.0 GB
    val.pt      899 images (Milestone 1 validation split) ~0.18 GB
    test.pt   5,794 images (CUB_test)                     ~1.16 GB
Unlike colorization, the 9 grayscale photos are kept: their captions are still valid.

Each file is a dict: features [N, regions, channels] float16, indices (which image of the Hugging
Face split each row is), split, source ("train" or "test" Hugging Face split), grid, image_size
and the encoder that produced them.

Usage:
    python -m src.captioning.features --encoder-checkpoint checkpoints/resnet50_pretrained_best/best.pt
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

import torch
from torch.utils.data import DataLoader, Dataset

from src.colorization.encoder import ResNetEncoder, encoder_spec, load_encoder
from src.data.transforms import IMAGE_SIZE, build_eval_transform

PathLike = Union[str, Path]
FEATURES_DIR = Path("outputs/captioning/features")
SPLITS = ("train", "val", "test")
SOURCE = {"train": "train", "val": "train", "test": "test"}  # which Hugging Face split each split comes from


class _Images(Dataset):
    """Images of one Hugging Face split, preprocessed exactly as in Milestone 1 evaluation."""

    def __init__(self, hf_dataset, indices: Sequence[int], image_size: int) -> None:
        self.hf_dataset = hf_dataset
        self.indices = [int(i) for i in indices]
        self.transform = build_eval_transform(image_size)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.transform(self.hf_dataset[self.indices[i]]["image"])


@torch.no_grad()
def extract_features(encoder: ResNetEncoder, hf_dataset, indices: Sequence[int], image_size: int = IMAGE_SIZE,
                     batch_size: int = 64, num_workers: int = 2, device: Union[str, torch.device] = "cpu",
                     log_every: int = 20) -> torch.Tensor:
    """Return layer4 features of the given images as [N, regions, channels] float16 (on the CPU)."""
    device = torch.device(device)
    encoder = encoder.to(device).eval()  # eval: BatchNorm uses its stored statistics, so output is fixed
    loader = DataLoader(_Images(hf_dataset, indices, image_size), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == "cuda")
    chunks, start = [], time.perf_counter()
    for step, images in enumerate(loader, 1):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            grid = encoder(images.to(device, non_blocking=True))[-1]  # layer4: [B, 2048, 7, 7]
        chunks.append(grid.flatten(2).transpose(1, 2).half().cpu())  # [B, 49, 2048]
        if log_every and step % log_every == 0:
            done = min(step * batch_size, len(loader.dataset))
            print(f"  {done}/{len(loader.dataset)} images ({time.perf_counter() - start:.0f}s)", flush=True)
    return torch.cat(chunks) if chunks else torch.empty(0)


def split_indices(split: str, test_size: int, split_file: Optional[dict] = None) -> list[int]:
    """Image indices of a split: the Milestone 1 train / val split of CUB_train, or all of CUB_test."""
    if split == "test":
        return list(range(test_size))
    if split_file is None:
        from src.data.splits import load_split
        split_file = load_split()
    return [int(i) for i in split_file[split]]


def save_features(path: PathLike, features: torch.Tensor, indices: Sequence[int], split: str,
                  image_size: int, encoder: dict[str, Any], grid: Sequence[int]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": features, "indices": [int(i) for i in indices], "split": split,
                "source": SOURCE[split], "grid": list(grid), "image_size": image_size, "encoder": encoder}, path)
    return path


def load_features(path: PathLike) -> dict[str, Any]:
    """Load a features file written by :func:`save_features`."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if len(data["features"]) != len(data["indices"]):
        raise ValueError(f"{path}: {len(data['features'])} feature rows but {len(data['indices'])} indices")
    return data


def extract_all(encoder_checkpoint: PathLike, output_dir: PathLike = FEATURES_DIR, splits: Iterable[str] = SPLITS,
                image_size: int = IMAGE_SIZE, batch_size: int = 64, num_workers: int = 2,
                device: str = "auto", datasets=None, split_file: Optional[dict] = None,
                overwrite: bool = False) -> dict[str, Path]:
    """Extract and save the features of every split. Existing files are kept unless ``overwrite``.

    ``datasets`` and ``split_file`` replace the CUB download and the saved split (used by the tests).
    """
    from src.training.train import resolve_device

    device = resolve_device(device)
    encoder = load_encoder(encoder_checkpoint).freeze()
    spec = {**encoder_spec(encoder_checkpoint), "checkpoint": str(encoder_checkpoint)}
    if datasets is None:
        from src.data.data_loader import load_cub_dataset
        datasets = load_cub_dataset()
    hf = {"train": datasets[0], "test": datasets[1]}

    saved = {}
    for split in splits:
        path = Path(output_dir) / f"{split}.pt"
        if path.exists() and not overwrite:
            print(f"{split}: {path} exists, kept (use --overwrite to extract again)")
            saved[split] = path
            continue
        indices = split_indices(split, len(hf["test"]), split_file)
        print(f"{split}: extracting {len(indices)} images on {device}...", flush=True)
        start = time.perf_counter()
        features = extract_features(encoder, hf[SOURCE[split]], indices, image_size, batch_size, num_workers, device)
        side = round(features.shape[1] ** 0.5)
        saved[split] = save_features(path, features, indices, split, image_size, spec, (side, side))
        size_gb = features.numel() * features.element_size() / 1e9
        print(f"{split}: {tuple(features.shape)} float16, {size_gb:.2f} GB, "
              f"{time.perf_counter() - start:.0f}s -> {path}", flush=True)
    return saved


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract frozen-encoder features for captioning.")
    parser.add_argument("--encoder-checkpoint", required=True, help="Milestone 1 classification best.pt")
    parser.add_argument("--output-dir", default=str(FEATURES_DIR))
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    extract_all(args.encoder_checkpoint, args.output_dir, args.splits, args.image_size, args.batch_size,
                args.num_workers, args.device, overwrite=args.overwrite)
