"""Colorization task: train, evaluate, gray baseline and predict. ``src.cli`` calls these functions.

Commands (see configs/colorization.yaml):
    python -m src.cli train    --task colorization --config configs/colorization.yaml
    python -m src.cli evaluate --task colorization --baseline --split test           # gray baseline
    python -m src.cli evaluate --task colorization --checkpoint outputs/runs/<run>/best.pt --split test
    python -m src.cli predict  --task colorization --checkpoint outputs/runs/<run>/best.pt --image bird.jpg
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.colorization import dataset as data
from src.colorization.color import lab_to_rgb, rgb_to_lab
from src.colorization.decoder import ColorizationNet, build_colorization_model
from src.colorization.encoder import ResNetEncoder, build_classifier, encoder_spec, load_encoder
from src.colorization.train import ColorizationConfig, evaluate_model, fit_colorization
from src.colorization.visualize import plot_history, save_examples
from src.models import count_parameters
from src.training.train import resolve_device, set_seed

PathLike = Union[str, Path]
BASELINE_DIR = Path("outputs/colorization/gray_baseline")


# ----- building and loading models ------------------------------------------------------------

def _model_from_config(spec: dict[str, Any], config: ColorizationConfig) -> ColorizationNet:
    encoder = ResNetEncoder(build_classifier(spec["model_name"], spec["num_classes"], spec.get("model_kwargs")))
    return build_colorization_model(encoder, config.trainable_stages, config.decoder_channels,
                                    config.bottleneck_channels, config.skip_connections)


def load_colorization_model(checkpoint_path: PathLike, device: Union[str, torch.device] = "cpu"
                            ) -> tuple[ColorizationNet, dict[str, Any]]:
    """Rebuild a trained colorization model from its own best.pt (no classification checkpoint needed)."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    spec = (checkpoint.get("extra") or {}).get("encoder")
    if not spec:
        raise ValueError(f"{checkpoint_path} is not a colorization checkpoint (no encoder spec)")
    model = _model_from_config(spec, ColorizationConfig.from_dict(checkpoint["config"]))
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), checkpoint


def build_model(config: ColorizationConfig) -> tuple[ColorizationNet, dict[str, Any]]:
    """A new model (encoder from the Milestone 1 checkpoint) or one continued from ``init_checkpoint``."""
    if config.init_checkpoint:
        model, checkpoint = load_colorization_model(config.init_checkpoint)
        model.encoder.unfreeze().freeze()  # reset, then apply this run's choice of trainable stages
        if config.trainable_stages:
            model.encoder.unfreeze(config.trainable_stages)
        return model, checkpoint["extra"]["encoder"]
    if not config.encoder_checkpoint:
        raise ValueError("Set train.encoder_checkpoint (the Milestone 1 best.pt) or train.init_checkpoint")
    encoder = load_encoder(config.encoder_checkpoint)
    model = build_colorization_model(encoder, config.trainable_stages, config.decoder_channels,
                                     config.bottleneck_channels, config.skip_connections)
    return model, encoder_spec(config.encoder_checkpoint)


# ----- training -------------------------------------------------------------------------------

def train_colorization(config: ColorizationConfig, run_dir: PathLike, num_workers: int = 2,
                       image_size: int = data.IMAGE_SIZE, tracker=None) -> dict[str, Any]:
    """Train on CUB pairs; writes best.pt, last.pt, history.json and curves.png to ``run_dir``."""
    set_seed(config.seed, config.deterministic)
    model, spec = build_model(config)
    total, trainable = count_parameters(model)
    train_loader, val_loader, _ = data.get_colorization_dataloaders(
        batch_size=config.batch_size, num_workers=num_workers, image_size=image_size, seed=config.seed)

    extra = {"encoder": spec, "image_size": image_size, "total_params": total, "trainable_params": trainable}
    if tracker is not None:
        tracker.log_params({**config.to_dict(), "image_size": image_size, "num_workers": num_workers,
                            "encoder_model": spec["model_name"], "total_params": total,
                            "trainable_params": trainable, "train_images": len(train_loader.dataset),
                            "val_images": len(val_loader.dataset)})
        extra["mlflow_run_id"] = tracker.run_id

    frozen = "fully frozen" if not config.trainable_stages else f"trainable: {', '.join(config.trainable_stages)}"
    print(f"Colorization: {spec['model_name']} encoder ({frozen}), {trainable:,} of {total:,} parameters trained, "
          f"{len(train_loader.dataset)} train / {len(val_loader.dataset)} val images -> {run_dir}")

    def report(epoch: int, metrics: dict[str, float]) -> None:
        print(f"epoch {epoch:3d}/{config.epochs}  lr={metrics['lr']:.6f}  train_loss={metrics['train_loss']:.4f}  "
              f"val_loss={metrics['val_loss']:.4f}  val_psnr={metrics['val_psnr']:.2f} dB  "
              f"val_mae={metrics['val_mae']:.4f}  ({metrics['epoch_seconds']:.0f}s)", flush=True)
        if tracker is not None:
            tracker.log_epoch(epoch, metrics)

    result = fit_colorization(model, train_loader, val_loader, config, Path(run_dir), on_epoch_end=report,
                              checkpoint_extra=extra)
    curves = plot_history(Path(run_dir) / "history.json")
    if tracker is not None:
        tracker.log_run_outputs(result)
        tracker.log_artifact(curves)
    stop = " (stopped early)" if result["stopped_early"] else ""
    print(f"Best val_loss: {result['best_metric']:.4f} at epoch {result['best_epoch']}{stop}")
    return result


# ----- evaluation -----------------------------------------------------------------------------

def _split_loader(split: str, batch_size: int, num_workers: int, image_size: int):
    train_loader, val_loader, test_loader = data.get_colorization_dataloaders(
        batch_size=batch_size, num_workers=num_workers, image_size=image_size)
    return {"val": val_loader, "test": test_loader}[split]


def _example_batch(dataset, num_examples: int):
    """Evenly spaced images (the splits are sorted by species, so this spreads over species)."""
    positions = np.linspace(0, len(dataset) - 1, num_examples).round().astype(int)
    inputs, ab, lightness = zip(*(dataset[int(p)] for p in positions))
    titles = [f"#{dataset.indices[int(p)]}" for p in positions]
    return torch.stack(inputs), torch.stack(ab), torch.stack(lightness), titles


def evaluate_colorization(checkpoint_path: Optional[PathLike] = None, split: str = "test", batch_size: int = 32,
                          num_workers: int = 2, device: str = "auto", num_examples: int = 8,
                          output_dir: Optional[PathLike] = None) -> dict[str, Any]:
    """Score a checkpoint, or the gray baseline when ``checkpoint_path`` is None, on ``split``.

    Writes ``<split>_metrics.json`` and ``<split>_examples.png`` next to the checkpoint (baseline:
    outputs/colorization/gray_baseline/).
    """
    device = resolve_device(device)
    if checkpoint_path is None:
        model, image_size, name = None, data.IMAGE_SIZE, "gray baseline (no color)"
        directory = Path(output_dir or BASELINE_DIR)
    else:
        model, checkpoint = load_colorization_model(checkpoint_path, device)
        image_size = (checkpoint.get("extra") or {}).get("image_size", data.IMAGE_SIZE)
        name, directory = str(checkpoint_path), Path(output_dir or Path(checkpoint_path).parent)
    loader = _split_loader(split, batch_size, num_workers, image_size)
    metrics = evaluate_model(model, loader, device, amp=device.type == "cuda")
    metrics.update({"images": len(loader.dataset), "split": split, "model": name})

    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{split}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    inputs, target_ab, lightness, titles = _example_batch(loader.dataset, num_examples)
    with torch.no_grad():
        predicted_ab = torch.zeros_like(target_ab) if model is None else model(inputs.to(device)).float().cpu()
    save_examples(directory / f"{split}_examples.png", lightness, predicted_ab, target_ab, titles)
    print(f"{name} on {split} ({metrics['images']} images): L1 {metrics['loss']:.4f}  "
          f"PSNR {metrics['psnr']:.2f} dB  MAE {metrics['mae']:.4f} ({metrics['mae'] * 255:.1f}/255)  "
          f"-> {directory}")
    return metrics


# ----- inference ------------------------------------------------------------------------------

def colorize_image(model: ColorizationNet, image: Image.Image, image_size: int = data.IMAGE_SIZE,
                   device: Union[str, torch.device] = "cpu") -> torch.Tensor:
    """Colorize one photo (color or gray) at its full resolution; returns RGB [3, H, W] in [0, 1].

    The model sees the image with its short side resized to ``image_size`` (no crop, any aspect
    ratio). Its predicted ab is upsampled to the full size and combined with the full-size L,
    so the result keeps all of the original's detail.
    """
    to_tensor = data.T.Compose([data.ToRGB(), data.T.ToImage(), data.T.ToDtype(torch.float32, scale=True)])
    full = to_tensor(image)
    small = data.T.functional.resize(full, image_size, antialias=True)
    inputs, _, _ = data.lab_pair(small)
    with torch.no_grad():
        predicted_ab = model(inputs.unsqueeze(0).to(device)).float().cpu()
    predicted_ab = F.interpolate(predicted_ab, size=full.shape[-2:], mode="bilinear", align_corners=False)[0]
    lightness = rgb_to_lab(full)[:1]
    return lab_to_rgb(torch.cat([lightness, predicted_ab * data.AB_SCALE]))


def predict_colorization(checkpoint_path: PathLike, image_paths: Sequence[PathLike],
                         output_dir: PathLike = "outputs/colorization/predictions", device: str = "auto"
                         ) -> list[Path]:
    """Save ``<name>_colorized.png`` for every image (color photos are converted to gray first)."""
    device = resolve_device(device)
    model, checkpoint = load_colorization_model(checkpoint_path, device)
    image_size = (checkpoint.get("extra") or {}).get("image_size", data.IMAGE_SIZE)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for path in map(Path, image_paths):
        with Image.open(path) as image:
            rgb = colorize_image(model, image, image_size, device)
        array = (rgb.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        target = output_dir / f"{path.stem}_colorized.png"
        Image.fromarray(array).save(target)
        saved.append(target)
        print(f"{path} -> {target}")
    return saved
