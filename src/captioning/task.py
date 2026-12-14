"""Captioning task entry points; ``src.cli`` calls these.

    python -m src.cli train --task captioning --config configs/captioning.yaml                  # attention
    python -m src.cli train --task captioning --set train.decoder=lstm --run-name captioning_lstm   # baseline

If the feature files are missing, they are extracted first from ``train.encoder_checkpoint``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Union

import torch

from src.captioning import dataset as data
from src.captioning.decoder import build_decoder
from src.captioning.features import SPLITS, extract_all
from src.captioning.train import CaptionConfig, fit_captioning, plot_history
from src.data.captions import Vocabulary
from src.models import count_parameters
from src.training.train import set_seed

PathLike = Union[str, Path]
SAMPLE_PHOTOS = 3  # validation photos whose greedy caption is printed every epoch


def ensure_features(config: CaptionConfig, num_workers: int = 2) -> None:
    """Extract the feature files that are missing (needs ``encoder_checkpoint``)."""
    missing = [split for split in SPLITS if not (Path(config.features_dir) / f"{split}.pt").exists()]
    if not missing:
        return
    if not config.encoder_checkpoint:
        raise FileNotFoundError(f"Missing {', '.join(missing)} features in {config.features_dir}; set "
                                f"train.encoder_checkpoint to extract them")
    extract_all(config.encoder_checkpoint, config.features_dir, missing, num_workers=num_workers,
                device=config.device)


def train_captioning(config: CaptionConfig, run_dir: PathLike, num_workers: int = 0, tracker=None,
                     descriptions=None) -> dict[str, Any]:
    """Train one decoder; writes best.pt, last.pt, history.json and curves.png to ``run_dir``."""
    set_seed(config.seed, config.deterministic)
    ensure_features(config, num_workers)
    vocab = Vocabulary.load()
    descriptions = descriptions if descriptions is not None else data.load_descriptions()
    train_set = data.caption_dataset("train", config.features_dir, vocab, descriptions)
    val_pairs = data.caption_dataset("val", config.features_dir, vocab, descriptions, pairs=True)
    val_photos = data.caption_dataset("val", config.features_dir, vocab, descriptions)
    train_loader = data.caption_loader(train_set, config.batch_size, shuffle=True, seed=config.seed,
                                       num_workers=num_workers)
    val_loader = data.caption_loader(val_pairs, config.batch_size, num_workers=num_workers)

    feature_dim = train_set.features.shape[-1]
    decoder = build_decoder(config.decoder, len(vocab), feature_dim=feature_dim, pad_id=vocab.pad_id,
                            **config.decoder_kwargs())
    total, trainable = count_parameters(decoder)
    picks = torch.linspace(0, len(val_photos) - 1, SAMPLE_PHOTOS).round().long()
    sample_features = torch.stack([val_photos[int(i)][0] for i in picks])
    extra = {"encoder": train_set.encoder, "feature_dim": feature_dim, "regions": train_set.features.shape[1],
             "trainable_params": trainable}

    if tracker is not None:
        tracker.log_params({**config.to_dict(), "num_workers": num_workers, "vocab_size": len(vocab),
                            "encoder_model": train_set.encoder.get("model_name"), "trainable_params": trainable,
                            "train_pairs": len(train_set), "train_photos": len(train_set.features),
                            "val_pairs": len(val_pairs)})
        extra["mlflow_run_id"] = tracker.run_id

    print(f"Captioning: {config.decoder} decoder, {trainable:,} parameters trained (encoder frozen, "
          f"features from {train_set.encoder.get('model_name')}), {len(train_set):,} training captions of "
          f"{len(train_set.features):,} photos, {len(val_pairs):,} validation captions -> {run_dir}")
    for i, pick in enumerate(picks.tolist()):
        print(f"  sample {i + 1}: validation photo #{val_photos.indices[pick]}, a reference: "
              f"\"{val_photos.references[pick][0]}\"")

    def report(epoch: int, metrics: dict[str, Any]) -> None:
        print(f"epoch {epoch:3d}/{config.epochs}  lr={metrics['lr']:.6f}  "
              f"train_ce={metrics['train_cross_entropy']:.4f}  val_loss={metrics['val_loss']:.4f}  "
              f"val_ppl={metrics['val_perplexity']:.1f}  ({metrics['epoch_seconds']:.0f}s)", flush=True)
        for i, caption in enumerate(metrics.get("samples", [])):
            print(f"    sample {i + 1}: {caption}", flush=True)
        if tracker is not None:
            tracker.log_epoch(epoch, {k: v for k, v in metrics.items() if k != "samples"})

    result = fit_captioning(decoder, train_loader, val_loader, vocab, config, Path(run_dir), sample_features,
                            report, extra)
    curves = plot_history(Path(run_dir) / "history.json")
    if tracker is not None:
        tracker.log_run_outputs(result)
        tracker.log_artifact(curves)
    stop = " (stopped early)" if result["stopped_early"] else ""
    print(f"Best val_loss: {result['best_metric']:.4f} at epoch {result['best_epoch']}{stop}")
    return result
