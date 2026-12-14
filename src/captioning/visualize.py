"""Figures for captioning: photos with generated vs human captions, and attention maps."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Sequence, Union

import torch
import torch.nn.functional as F

PathLike = Union[str, Path]


def _wrap(text: str, width: int = 46) -> str:
    return "\n".join(textwrap.wrap(text, width)) or "(empty)"


def save_caption_examples(path: PathLike, images: Sequence, generated: Sequence[str],
                          references: Sequence[Sequence[str]], titles: Sequence[str], columns: int = 3) -> Path:
    """Grid of photos; under each: the generated caption and two human references."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = (len(images) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 5.6 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, caption, refs, title in zip(axes.flat, images, generated, references, titles):
        ax.imshow(image)
        ax.set_title(title, fontsize=9)
        text = f"MODEL: {_wrap(caption)}\n\nHUMAN: {_wrap(refs[0])}" + (f"\nHUMAN: {_wrap(refs[1])}" if len(refs) > 1 else "")
        ax.text(0.0, -0.03, text, transform=ax.transAxes, va="top", ha="left", fontsize=8, family="monospace")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return path


def save_attention_map(path: PathLike, image, words: Sequence[str], alphas: torch.Tensor, image_size: int = 224,
                       columns: int = 5) -> Path:
    """One panel per generated word: the letterboxed photo with that word's attention as a heat map.

    alphas [words, regions]; the regions form a square grid (7 x 7 for ResNet-50 at 224).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from src.data.transforms import Letterbox

    side = round(alphas.shape[1] ** 0.5)
    picture = np.asarray(Letterbox(image_size)(image.convert("RGB")))
    maps = F.interpolate(alphas.float().view(-1, 1, side, side), size=(image_size, image_size), mode="bilinear",
                         align_corners=False).squeeze(1)
    panels = len(words) + 1
    rows = (panels + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(2.6 * columns, 2.8 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    axes.flat[0].imshow(picture)
    axes.flat[0].set_title("photo", fontsize=10)
    for ax, word, heat in zip(list(axes.flat)[1:], words, maps):
        ax.imshow(picture)
        ax.imshow(heat.numpy(), cmap="jet", alpha=0.45)
        ax.set_title(word, fontsize=11)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return path
