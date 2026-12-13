"""Figures for colorization: example grids and training curves."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence, Union

import torch

from src.colorization.color import gray_from_lightness
from src.colorization.metrics import rebuild_rgb

PathLike = Union[str, Path]


def _image(tensor: torch.Tensor):
    return tensor.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy()


def save_examples(path: PathLike, lightness: torch.Tensor, predicted_ab: torch.Tensor, target_ab: torch.Tensor,
                  titles: Optional[Sequence[str]] = None) -> Path:
    """One row per image: grayscale input | predicted colors | ground truth."""
    import matplotlib.pyplot as plt

    count = len(lightness)
    gray = gray_from_lightness(lightness.cpu())
    predicted = rebuild_rgb(lightness.cpu(), predicted_ab.cpu())
    target = rebuild_rgb(lightness.cpu(), target_ab.cpu())
    fig, axes = plt.subplots(count, 3, figsize=(7.5, 2.6 * count), squeeze=False)
    for row in range(count):
        for column, (image, name) in enumerate(zip((gray[row], predicted[row], target[row]),
                                                   ("grayscale input", "predicted", "ground truth"))):
            axes[row, column].imshow(_image(image))
            axes[row, column].axis("off")
            if row == 0:
                axes[row, column].set_title(name, fontsize=10)
        if titles is not None:
            axes[row, 0].text(-0.04, 0.5, titles[row], transform=axes[row, 0].transAxes, rotation=90,
                              va="center", ha="right", fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_history(history_path: PathLike, output_path: Optional[PathLike] = None) -> Path:
    """Training vs validation L1 loss, and validation PSNR, per epoch (from history.json)."""
    import matplotlib.pyplot as plt

    history = json.loads(Path(history_path).read_text(encoding="utf-8"))["history"]
    epochs = [h["epoch"] for h in history]
    fig, (loss_ax, psnr_ax) = plt.subplots(1, 2, figsize=(10, 3.6))
    loss_ax.plot(epochs, [h["train_loss"] for h in history], label="train")
    loss_ax.plot(epochs, [h["val_loss"] for h in history], label="validation")
    loss_ax.set(xlabel="epoch", ylabel="L1 loss on ab / 110", title="Loss")
    loss_ax.legend()
    psnr_ax.plot(epochs, [h["val_psnr"] for h in history], color="tab:green")
    psnr_ax.set(xlabel="epoch", ylabel="PSNR (dB)", title="Validation PSNR")
    for ax in (loss_ax, psnr_ax):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    output_path = Path(output_path or Path(history_path).with_name("curves.png"))
    fig.savefig(output_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return output_path
