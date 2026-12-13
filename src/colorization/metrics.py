"""Colorization metrics, computed on the rebuilt RGB image (values in [0, 1]).

Both the prediction and the ground truth are rebuilt the same way, Lab(L, ab) -> RGB, with the
same L, so the scores measure only the colors.

    MAE  = mean |predicted - true| over pixels and channels (0 = perfect; x255 for 8-bit levels)
    PSNR = 10 * log10(1 / MSE) in dB, per image, then averaged (higher is better)

PSNR is a log scale: +3 dB means the squared error halved. An image whose colors are all
removed (the gray baseline) already scores fairly high, because its brightness is exact;
judge a model by how far it beats that baseline.
"""

from __future__ import annotations

import torch

from src.colorization.color import lab_to_rgb
from src.colorization.dataset import AB_SCALE

MIN_MSE = 1e-10  # caps the PSNR of a perfect prediction at 100 dB instead of infinity


def rebuild_rgb(lightness: torch.Tensor, ab_scaled: torch.Tensor) -> torch.Tensor:
    """L [N, 1, H, W] (0-100) + ab / AB_SCALE [N, 2, H, W] -> RGB [N, 3, H, W] in [0, 1]."""
    return lab_to_rgb(torch.cat([lightness, ab_scaled.float() * AB_SCALE], dim=1))


def image_scores(lightness: torch.Tensor, predicted_ab: torch.Tensor, target_ab: torch.Tensor
                 ) -> dict[str, torch.Tensor]:
    """Per-image scores [N]: ``ab_l1`` (the training loss), ``mae`` and ``psnr`` on RGB."""
    predicted = rebuild_rgb(lightness, predicted_ab)
    target = rebuild_rgb(lightness, target_ab)
    mse = ((predicted - target) ** 2).flatten(1).mean(dim=1)
    return {
        "ab_l1": (predicted_ab.float() - target_ab.float()).abs().flatten(1).mean(dim=1),
        "mae": (predicted - target).abs().flatten(1).mean(dim=1),
        "psnr": 10 * torch.log10(1.0 / mse.clamp(min=MIN_MSE)),
    }


class MetricAverager:
    """Accumulate per-image scores over batches; :meth:`result` returns the means."""

    def __init__(self) -> None:
        self.totals: dict[str, float] = {}
        self.count = 0

    def update(self, scores: dict[str, torch.Tensor]) -> None:
        for name, values in scores.items():
            self.totals[name] = self.totals.get(name, 0.0) + float(values.sum())
        self.count += len(next(iter(scores.values())))

    def result(self) -> dict[str, float]:
        if self.count == 0:
            raise ValueError("No images were scored")
        return {name: total / self.count for name, total in self.totals.items()}
