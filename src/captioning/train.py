"""Step 4 of captioning: train a decoder on (features, inputs, targets) pairs.

One training step, for a batch of captions:
    scores, alphas = decoder(features, inputs)       teacher forcing (decoder.py)
    loss = cross_entropy(scores, targets)            -log p(true next word), <pad> positions skipped
         + attention_penalty * sum_i (1 - sum_t alpha_ti)^2     attention model only (Xu et al. 2015):
                                                     every region should get about 1 unit of attention
                                                     over the caption, so the model looks at the whole bird
    backward -> clip the gradient norm to grad_clip -> AdamW step

Only the decoder learns: the encoder is not part of this at all, only its saved features (step 1).
After every epoch the validation captions are scored the same way (no learning): validation loss
and perplexity = exp(loss), roughly how many words the model is choosing between on average.
Three fixed validation photos get a greedy caption printed, to watch them improve.

best.pt keeps the epoch with the lowest validation loss; last.pt also keeps the optimizer state.
Both store the vocabulary and the encoder that made the features, so step 5 needs nothing else.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch
from torch import nn

from src.captioning.decoder import ATTENTION_DIM, DECODERS, DROPOUT, EMBED_DIM, HIDDEN_DIM, PROJECT_DIM, build_decoder
from src.data.captions import Vocabulary
from src.training.checkpoint import save_checkpoint
from src.training.train import build_scheduler, resolve_device, set_seed

EpochCallback = Callable[[int, dict[str, Any]], None]


@dataclass
class CaptionConfig:
    """Settings for one captioning run (the ``train:`` section of configs/captioning.yaml)."""

    decoder: str = "attention"                 # "attention" (main model) or "lstm" (baseline)
    features_dir: str = "outputs/captioning/features"
    encoder_checkpoint: Optional[str] = None   # used only to extract the features if they are missing
    embed_dim: int = EMBED_DIM
    hidden_dim: int = HIDDEN_DIM
    project_dim: int = PROJECT_DIM
    attention_dim: int = ATTENTION_DIM
    dropout: float = DROPOUT
    epochs: int = 20
    batch_size: int = 64
    optimizer: str = "adamw"
    learning_rate: float = 4e-4
    weight_decay: float = 1e-4
    scheduler: str = "cosine"
    warmup_epochs: int = 1
    min_lr: float = 0.0
    step_size: int = 10
    gamma: float = 0.1
    plateau_patience: int = 2
    grad_clip: float = 5.0
    attention_penalty: float = 1.0
    label_smoothing: float = 0.0
    early_stopping_patience: Optional[int] = 4
    monitor: str = "val_loss"
    amp: bool = True
    seed: int = 42
    deterministic: bool = False
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.decoder not in DECODERS:
            raise ValueError(f"decoder must be one of {', '.join(DECODERS)}, got {self.decoder!r}")
        if self.optimizer not in ("adam", "adamw"):
            raise ValueError(f"optimizer must be adam or adamw, got {self.optimizer!r}")
        if self.scheduler not in ("none", "cosine", "step", "plateau"):
            raise ValueError(f"scheduler must be none, cosine, step or plateau, got {self.scheduler!r}")
        if self.monitor != "val_loss":
            raise ValueError("monitor must be val_loss for captioning")
        if not 0 <= self.warmup_epochs < self.epochs:
            raise ValueError(f"warmup_epochs must be in [0, epochs), got {self.warmup_epochs}")

    def decoder_kwargs(self) -> dict[str, Any]:
        kwargs = {"embed_dim": self.embed_dim, "hidden_dim": self.hidden_dim, "project_dim": self.project_dim,
                  "dropout": self.dropout}
        if self.decoder == "attention":
            kwargs["attention_dim"] = self.attention_dim
        return kwargs

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "CaptionConfig":
        unknown = sorted(set(values) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"Unknown captioning setting(s): {', '.join(unknown)}")
        return cls(**values)


def attention_coverage_penalty(alphas: torch.Tensor, targets: torch.Tensor, pad_id: int) -> torch.Tensor:
    """sum_i (1 - sum_t alpha_ti)^2 per caption, averaged over the batch. Padding steps are not counted.

    alphas [B, T, R], targets [B, T].
    """
    mask = (targets != pad_id).unsqueeze(2).to(alphas.dtype)          # [B, T, 1]
    coverage = (alphas * mask).sum(dim=1)                             # [B, R]: attention each region received
    return ((1.0 - coverage) ** 2).sum(dim=1).mean()


def caption_losses(decoder: nn.Module, features: torch.Tensor, inputs: torch.Tensor, targets: torch.Tensor,
                   pad_id: int, attention_penalty: float = 0.0, label_smoothing: float = 0.0
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """(total loss to minimize, cross-entropy alone) for one batch."""
    scores, alphas = decoder(features, inputs)
    cross_entropy = nn.functional.cross_entropy(scores.float().reshape(-1, scores.shape[-1]), targets.reshape(-1),
                                                ignore_index=pad_id, label_smoothing=label_smoothing)
    total = cross_entropy
    if alphas is not None and attention_penalty > 0:
        total = total + attention_penalty * attention_coverage_penalty(alphas.float(), targets, pad_id)
    return total, cross_entropy


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")


def train_one_epoch(decoder, loader, optimizer, device, config: CaptionConfig, pad_id: int,
                    scaler: torch.amp.GradScaler) -> dict[str, float]:
    decoder.train()
    penalty = config.attention_penalty if decoder.uses_attention else 0.0
    sums = {"loss": 0.0, "cross_entropy": 0.0}
    count = 0
    for features, inputs, targets in loader:
        features, inputs, targets = (t.to(device, non_blocking=True) for t in (features, inputs, targets))
        with _autocast(device, config.amp):
            total, cross_entropy = caption_losses(decoder, features, inputs, targets, pad_id, penalty,
                                                  config.label_smoothing)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)                                  # clip the true gradient, not the scaled one
        nn.utils.clip_grad_norm_(decoder.parameters(), config.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        sums["loss"] += total.item() * len(inputs)
        sums["cross_entropy"] += cross_entropy.item() * len(inputs)
        count += len(inputs)
    return {name: value / count for name, value in sums.items()}


@torch.no_grad()
def validation_loss(decoder, loader, device, pad_id: int, amp: bool = False) -> float:
    """Mean cross-entropy per word on validation pairs (teacher forcing, no learning)."""
    decoder.eval()
    total, words = 0.0, 0
    for features, inputs, targets in loader:
        features, inputs, targets = (t.to(device) for t in (features, inputs, targets))
        with _autocast(device, amp):
            scores, _ = decoder(features, inputs)
        total += nn.functional.cross_entropy(scores.float().reshape(-1, scores.shape[-1]), targets.reshape(-1),
                                             ignore_index=pad_id, reduction="sum").item()
        words += (targets != pad_id).sum().item()
    return total / max(words, 1)


@torch.no_grad()
def sample_captions(decoder, features: torch.Tensor, vocab: Vocabulary, device) -> list[str]:
    decoder.eval()
    ids, _ = decoder.greedy(features.to(device), vocab.start_id, vocab.end_id)
    return [vocab.decode(row.tolist()) for row in ids]


def fit_captioning(decoder: nn.Module, train_loader, val_loader, vocab: Vocabulary, config: CaptionConfig,
                   run_dir: Path, sample_features: Optional[torch.Tensor] = None,
                   on_epoch_end: Optional[EpochCallback] = None,
                   checkpoint_extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Train for up to ``config.epochs``; write best.pt, last.pt and history.json to ``run_dir``."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config.seed, config.deterministic)
    device = resolve_device(config.device)
    decoder.to(device)
    optimizer_class = torch.optim.AdamW if config.optimizer == "adamw" else torch.optim.Adam
    optimizer = optimizer_class(decoder.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = build_scheduler(optimizer, config)
    use_amp = config.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    extra = {**(checkpoint_extra or {}), "vocab": vocab.itos}

    history: list[dict[str, Any]] = []
    best_loss: Optional[float] = None
    best_epoch: Optional[int] = None
    stopped_early = False
    for epoch in range(1, config.epochs + 1):
        start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_metrics = train_one_epoch(decoder, train_loader, optimizer, device, config, vocab.pad_id, scaler)
        val_loss = validation_loss(decoder, val_loader, device, vocab.pad_id, use_amp)
        metrics: dict[str, Any] = {
            "epoch": epoch, "train_loss": train_metrics["loss"], "train_cross_entropy": train_metrics["cross_entropy"],
            "val_loss": val_loss, "val_perplexity": math.exp(min(val_loss, 50)), "lr": lr,
            "epoch_seconds": time.perf_counter() - start}
        if sample_features is not None:
            metrics["samples"] = sample_captions(decoder, sample_features, vocab, device)
        history.append(metrics)

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        elif scheduler is not None:
            scheduler.step()

        numeric = {k: v for k, v in metrics.items() if k != "samples"}
        save_checkpoint(run_dir / "last.pt", decoder, optimizer, epoch, numeric, config.to_dict(), extra)
        if best_loss is None or val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            save_checkpoint(run_dir / "best.pt", decoder, None, epoch, numeric, config.to_dict(), extra)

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


def load_caption_model(checkpoint_path, device="cpu") -> tuple[nn.Module, Vocabulary, dict[str, Any]]:
    """Rebuild a trained decoder and its vocabulary from its best.pt."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = CaptionConfig.from_dict(checkpoint["config"])
    vocab = Vocabulary(checkpoint["extra"]["vocab"][4:])
    decoder = build_decoder(config.decoder, len(vocab), feature_dim=checkpoint["extra"].get("feature_dim", 2048),
                            pad_id=vocab.pad_id, **config.decoder_kwargs())
    decoder.load_state_dict(checkpoint["model_state"])
    return decoder.to(device).eval(), vocab, checkpoint


def plot_history(history_path, output_path=None) -> Path:
    """Training vs validation loss and validation perplexity per epoch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    history = json.loads(Path(history_path).read_text(encoding="utf-8"))["history"]
    epochs = [h["epoch"] for h in history]
    fig, (loss_ax, ppl_ax) = plt.subplots(1, 2, figsize=(10, 3.6))
    loss_ax.plot(epochs, [h["train_cross_entropy"] for h in history], label="train")
    loss_ax.plot(epochs, [h["val_loss"] for h in history], label="validation")
    loss_ax.set(xlabel="epoch", ylabel="cross-entropy per word", title="Loss")
    loss_ax.legend()
    ppl_ax.plot(epochs, [h["val_perplexity"] for h in history], color="tab:green")
    ppl_ax.set(xlabel="epoch", ylabel="perplexity", title="Validation perplexity")
    for ax in (loss_ax, ppl_ax):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    output_path = Path(output_path or Path(history_path).with_name("curves.png"))
    fig.savefig(output_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return output_path
