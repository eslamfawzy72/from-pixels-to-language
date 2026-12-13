"""Training loop for colorization (the classification ``fit`` is built for labels and accuracy).

One step:
    gray input -> model -> predicted ab / AB_SCALE
    loss = mean |predicted - true| (L1)    -> backward -> optimizer step (decoder, plus any
                                              unfrozen encoder stages at a smaller learning rate)

Why L1 and not MSE: a gray bird can be red or blue. MSE is minimized by the average of the
possible colors, which drifts toward gray-brown; L1 is minimized by their median, which washes
out less. Some desaturation remains a known limitation of regression losses for colorization.

After every epoch the validation split is scored (L1, PSNR, MAE). ``best.pt`` keeps the epoch
with the lowest validation L1 (the quantity being trained). ``last.pt`` also stores the
optimizer state. ``history.json`` stores the settings and every epoch's metrics.

Mixed precision (``amp``, CUDA only) runs the convolutions in float16, roughly halving memory
and speeding up a T4 GPU; the loss and the metrics are computed in float32.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import torch
from torch import nn

from src.colorization.encoder import STAGES
from src.colorization.metrics import MetricAverager, image_scores
from src.training.checkpoint import save_checkpoint
from src.training.train import build_scheduler, resolve_device, set_seed

Batches = Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
EpochCallback = Callable[[int, dict[str, float]], None]


@dataclass
class ColorizationConfig:
    """Settings for one colorization run (the ``train:`` section of configs/colorization.yaml)."""

    encoder_checkpoint: Optional[str] = None  # Milestone 1 classification best.pt
    init_checkpoint: Optional[str] = None     # a colorization best.pt to continue from (Stage B)
    trainable_stages: list[str] = field(default_factory=list)  # [] = encoder fully frozen (Option A)
    encoder_lr_scale: float = 0.1             # unfrozen encoder stages learn at learning_rate * this
    skip_connections: bool = True
    decoder_channels: list[int] = field(default_factory=lambda: [256, 128, 64, 32])
    bottleneck_channels: int = 512
    epochs: int = 20
    batch_size: int = 32
    optimizer: str = "adamw"
    learning_rate: float = 5e-4
    weight_decay: float = 1e-4
    scheduler: str = "cosine"
    warmup_epochs: int = 1
    min_lr: float = 0.0
    step_size: int = 10
    gamma: float = 0.1
    plateau_patience: int = 3
    early_stopping_patience: Optional[int] = 5
    monitor: str = "val_loss"
    amp: bool = True
    seed: int = 42
    deterministic: bool = False
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.optimizer not in ("adam", "adamw", "sgd"):
            raise ValueError(f"optimizer must be adam, adamw or sgd, got {self.optimizer!r}")
        if self.scheduler not in ("none", "cosine", "step", "plateau"):
            raise ValueError(f"scheduler must be none, cosine, step or plateau, got {self.scheduler!r}")
        if self.monitor != "val_loss":
            raise ValueError("monitor must be val_loss for colorization")
        unknown = [stage for stage in self.trainable_stages if stage not in STAGES]
        if unknown:
            raise ValueError(f"Unknown trainable_stages {unknown}; choose from {STAGES}")
        if not 0 <= self.warmup_epochs < self.epochs:
            raise ValueError(f"warmup_epochs must be in [0, epochs), got {self.warmup_epochs}")
        if self.learning_rate <= 0 or self.encoder_lr_scale <= 0:
            raise ValueError("learning_rate and encoder_lr_scale must be > 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ColorizationConfig":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"Unknown colorization setting(s): {', '.join(unknown)}")
        return cls(**values)


def build_optimizer(model: nn.Module, config: ColorizationConfig) -> torch.optim.Optimizer:
    """Decoder at ``learning_rate``; unfrozen encoder stages at ``learning_rate * encoder_lr_scale``.

    The encoder is already trained, so it gets small updates; the decoder starts from random.
    Frozen parameters are left out entirely.
    """
    groups = [{"params": [p for p in model.decoder.parameters() if p.requires_grad], "lr": config.learning_rate}]
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    if encoder_params:
        groups.append({"params": encoder_params, "lr": config.learning_rate * config.encoder_lr_scale})
    if config.optimizer == "sgd":
        return torch.optim.SGD(groups, lr=config.learning_rate, momentum=0.9, weight_decay=config.weight_decay)
    optimizer_class = torch.optim.AdamW if config.optimizer == "adamw" else torch.optim.Adam
    return optimizer_class(groups, lr=config.learning_rate, weight_decay=config.weight_decay)


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")


def train_one_epoch(model: nn.Module, loader: Batches, optimizer: torch.optim.Optimizer, device: torch.device,
                    scaler: torch.amp.GradScaler, amp: bool) -> dict[str, float]:
    """One pass over ``loader``; returns the mean training L1 loss."""
    model.train()  # the encoder keeps its frozen stages in eval mode (see ResNetEncoder.train)
    criterion = nn.L1Loss()
    total, count = 0.0, 0
    for inputs, target_ab, _ in loader:
        inputs, target_ab = inputs.to(device, non_blocking=True), target_ab.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            predicted_ab = model(inputs)
        loss = criterion(predicted_ab.float(), target_ab)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(inputs)
        count += len(inputs)
    return {"loss": total / count}


@torch.no_grad()
def evaluate_model(model: Optional[nn.Module], loader: Batches, device: torch.device, amp: bool = False
                   ) -> dict[str, float]:
    """Mean L1 (as ``loss``), MAE and PSNR over ``loader``. ``model=None`` scores the gray baseline."""
    if model is not None:
        model.eval()
    averager = MetricAverager()
    for inputs, target_ab, lightness in loader:
        target_ab, lightness = target_ab.to(device), lightness.to(device)
        if model is None:
            predicted_ab = torch.zeros_like(target_ab)  # no color at all: the input itself
        else:
            with _autocast(device, amp):
                predicted_ab = model(inputs.to(device)).float()
        averager.update(image_scores(lightness, predicted_ab, target_ab))
    result = averager.result()
    result["loss"] = result.pop("ab_l1")
    return result


def fit_colorization(model: nn.Module, train_loader: Batches, val_loader: Batches, config: ColorizationConfig,
                     run_dir: Path, on_epoch_end: Optional[EpochCallback] = None,
                     checkpoint_extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Train for up to ``config.epochs`` epochs; write best.pt, last.pt and history.json to ``run_dir``."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config.seed, config.deterministic)
    device = resolve_device(config.device)
    model.to(device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    use_amp = config.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    history: list[dict[str, float]] = []
    best_loss: Optional[float] = None
    best_epoch: Optional[int] = None
    stopped_early = False
    for epoch in range(1, config.epochs + 1):
        start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, scaler, use_amp)
        val_metrics = evaluate_model(model, val_loader, device, use_amp)
        metrics = {"epoch": epoch, "train_loss": train_metrics["loss"], "val_loss": val_metrics["loss"],
                   "val_psnr": val_metrics["psnr"], "val_mae": val_metrics["mae"], "lr": lr,
                   "epoch_seconds": time.perf_counter() - start}
        history.append(metrics)

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(metrics["val_loss"])
        elif scheduler is not None:
            scheduler.step()

        save_checkpoint(run_dir / "last.pt", model, optimizer, epoch, metrics, config.to_dict(), checkpoint_extra)
        if best_loss is None or metrics["val_loss"] < best_loss:
            best_loss, best_epoch = metrics["val_loss"], epoch
            save_checkpoint(run_dir / "best.pt", model, None, epoch, metrics, config.to_dict(), checkpoint_extra)

        patience = config.early_stopping_patience
        stopped_early = patience is not None and epoch - best_epoch >= patience and epoch < config.epochs
        summary = {"config": config.to_dict(), "best_epoch": best_epoch, "best_metric": best_loss,
                   "stopped_early": stopped_early, "history": history}
        (run_dir / "history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if on_epoch_end is not None:
            on_epoch_end(epoch, metrics)
        if stopped_early:
            break

    return {"history": history, "best_epoch": best_epoch, "best_metric": best_loss,
            "stopped_early": stopped_early, "run_dir": str(run_dir)}
