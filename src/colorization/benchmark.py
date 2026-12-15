"""Benchmark: an open-source colorizer on our test photos, scored exactly like our models.

"Colorful Image Colorization" (Zhang, Isola and Efros, ECCV 2016) is used as it is, with the authors'
released weights (trained on ImageNet, not on CUB). The network is rebuilt here from the authors'
repository (https://github.com/richzhang/colorization, colorizers/eccv16.py, BSD-2 license); the
weights only load if every layer matches. To keep the comparison fair, it gets

    the same photos   (the 5,790 colorization test photos: CUB_test minus the 9 grayscale ones),
    the same crop     (short side resized to 224, center crop, as our evaluation),
    the same input    (the L channel of that crop; our model sees the same gray image),
    the same metrics  (metrics.image_scores: PSNR and MAE on the rebuilt RGB image, same L).

Differences: the network expects 256 x 256 inputs, so L is resized to 256 for it and its ab output
resized back to 224. It predicts a distribution over 313 color bins per pixel and outputs a
weighted mix of them, which favours vivid colors over safe gray-brown ones (the paper's aim);
PSNR and MAE reward the safe ones.

    python -m src.cli evaluate --task colorization --benchmark eccv16 --split test
    python -m src.cli evaluate --task colorization --benchmark eccv16 --split test --limit 64   # quick check on CPU
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional, Union

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.colorization import dataset as data
from src.colorization.metrics import MetricAverager, image_scores

PathLike = Union[str, Path]
BENCHMARK_DIR = Path("outputs/colorization/benchmark")
ECCV16_WEIGHTS = "https://colorizers.s3.us-east-2.amazonaws.com/colorization_release_v2-9b330a0b.pth"
ECCV16_SIZE = 256  # the network's input size


def _conv_block(channels: list[int], stride_last: int = 1, dilation: int = 1) -> list[nn.Module]:
    """3x3 conv + ReLU layers (the last one with ``stride_last``) followed by BatchNorm."""
    layers: list[nn.Module] = []
    for i, (cin, cout) in enumerate(zip(channels[:-1], channels[1:])):
        stride = stride_last if i == len(channels) - 2 else 1
        layers += [nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation), nn.ReLU(True)]
    return layers + [nn.BatchNorm2d(channels[-1])]


class ECCV16Colorizer(nn.Module):
    """Zhang et al. (2016) colorization network: L [N, 1, 256, 256] (0-100) -> ab [N, 2, 256, 256].

    The layer names (model1 ... model8, model_out) match the released weights.
    """

    L_CENTER, L_NORM, AB_NORM = 50.0, 100.0, 110.0

    def __init__(self) -> None:
        super().__init__()
        self.model1 = nn.Sequential(*_conv_block([1, 64, 64], stride_last=2))
        self.model2 = nn.Sequential(*_conv_block([64, 128, 128], stride_last=2))
        self.model3 = nn.Sequential(*_conv_block([128, 256, 256, 256], stride_last=2))
        self.model4 = nn.Sequential(*_conv_block([256, 512, 512, 512]))
        self.model5 = nn.Sequential(*_conv_block([512, 512, 512, 512], dilation=2))
        self.model6 = nn.Sequential(*_conv_block([512, 512, 512, 512], dilation=2))
        self.model7 = nn.Sequential(*_conv_block([512, 512, 512, 512]))
        self.model8 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(256, 313, kernel_size=1),  # scores of 313 quantized ab colors
        )
        self.model_out = nn.Conv2d(313, 2, kernel_size=1, bias=False)  # probabilities -> one ab value

    def forward(self, lightness: torch.Tensor) -> torch.Tensor:
        x = (lightness - self.L_CENTER) / self.L_NORM
        for stage in (self.model1, self.model2, self.model3, self.model4, self.model5, self.model6,
                      self.model7, self.model8):
            x = stage(x)
        ab = self.model_out(torch.softmax(x, dim=1))  # at 1/4 resolution
        return F.interpolate(ab, scale_factor=4, mode="bilinear", align_corners=False) * self.AB_NORM


def load_eccv16(device: Union[str, torch.device] = "cpu") -> ECCV16Colorizer:
    """The network with the authors' released weights (downloaded once, about 130 MB, hash-checked)."""
    model = ECCV16Colorizer()
    state = torch.hub.load_state_dict_from_url(ECCV16_WEIGHTS, map_location="cpu", check_hash=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def eccv16_predict_ab(model: ECCV16Colorizer, lightness: torch.Tensor) -> torch.Tensor:
    """L [N, 1, H, W] (0-100) -> ab / AB_SCALE [N, 2, H, W], the format our metrics expect."""
    size = lightness.shape[-2:]
    small = F.interpolate(lightness, size=(ECCV16_SIZE, ECCV16_SIZE), mode="bilinear", align_corners=False)
    ab = F.interpolate(model(small), size=size, mode="bilinear", align_corners=False)
    return (ab / data.AB_SCALE).clamp(-1.0, 1.0)


@torch.no_grad()
def evaluate_benchmark(name: str = "eccv16", split: str = "test", batch_size: int = 32, num_workers: int = 2,
                       limit: Optional[int] = None, device: str = "auto", num_examples: int = 8,
                       output_dir: Optional[PathLike] = None) -> dict[str, Any]:
    """Score the open-source colorizer on ``split``; writes <split>_<name>_metrics.json and _examples.png."""
    from src.colorization.task import _example_batch, _split_loader
    from src.colorization.visualize import save_examples
    from src.training.train import resolve_device

    if name != "eccv16":
        raise ValueError(f"Unknown colorization benchmark {name!r}; available: eccv16")
    device = resolve_device(device)
    model = load_eccv16(device)
    loader = _split_loader(split, batch_size, num_workers, data.IMAGE_SIZE)
    dataset = loader.dataset
    if limit:
        loader = DataLoader(Subset(dataset, range(min(limit, len(dataset)))), batch_size=batch_size,
                            num_workers=num_workers, shuffle=False)

    averager, start = MetricAverager(), time.time()
    for _, target_ab, lightness in loader:
        target_ab, lightness = target_ab.to(device), lightness.to(device)
        averager.update(image_scores(lightness, eccv16_predict_ab(model, lightness), target_ab))
    metrics = averager.result()
    metrics["loss"] = metrics.pop("ab_l1")
    metrics.update({"images": averager.count, "split": split, "method": name,
                    "model": "Zhang et al. 2016, Colorful Image Colorization (released weights, ImageNet, "
                             "not trained on CUB)",
                    "seconds": round(time.time() - start, 1)})

    directory = Path(output_dir or BENCHMARK_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{split}_{name}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _, target_ab, lightness, titles = _example_batch(dataset, num_examples)  # same photos as our models' figure
    predicted_ab = eccv16_predict_ab(model, lightness.to(device)).cpu()
    save_examples(directory / f"{split}_{name}_examples.png", lightness, predicted_ab, target_ab, titles)
    print(f"{name} on {split} ({metrics['images']} images): L1 {metrics['loss']:.4f}  PSNR {metrics['psnr']:.2f} dB  "
          f"MAE {metrics['mae']:.4f} ({metrics['mae'] * 255:.1f}/255)  -> {directory}")
    return metrics
