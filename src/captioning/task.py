"""Captioning task entry points; ``src.cli`` calls these.

    python -m src.cli train --task captioning --config configs/captioning.yaml                  # attention
    python -m src.cli train --task captioning --set train.decoder=lstm --run-name captioning_lstm   # baseline

    python -m src.cli evaluate --task captioning --checkpoint outputs/runs/<run>/best.pt --split test --beam-size 3
    python -m src.cli evaluate --task captioning --baseline --split test          # most common caption
    python -m src.cli evaluate --task captioning --benchmark blip --split test    # open-source BLIP (benchmark.py)
    python -m src.cli predict --task captioning --checkpoint outputs/runs/<run>/best.pt --image bird.jpg

If the feature files are missing, they are extracted first from ``train.encoder_checkpoint``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union

import json

import torch

from src.captioning import dataset as data
from src.captioning.decoder import build_decoder
from src.captioning.features import FEATURES_DIR, SPLITS, extract_all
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
             "image_size": train_set.image_size, "trainable_params": trainable}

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


# ----- evaluation (step 5) --------------------------------------------------------------------

BASELINE_DIR = Path("outputs/captioning/baseline")
EXAMPLES = 6  # photos per example figure (best, worst and evenly spaced)


def _method(beam_size: int) -> str:
    return "greedy" if beam_size == 1 else f"beam{beam_size}"


def _training_descriptions(descriptions: dict[str, list[str]]) -> list[str]:
    from src.data.splits import load_split
    return [descriptions["train"][i] for i in load_split()["train"]]


def _photos(source: str, indices):
    """PIL photos of the given dataset indices (from the cached CUB download)."""
    from src.data.data_loader import load_cub_dataset
    hf = dict(zip(("train", "test"), load_cub_dataset()))[source]
    return [hf[int(i)]["image"] for i in indices]


def score_captions(references, generated, indices, directory: PathLike, stem: str,
                   info: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score ``generated[i]`` against ``references[i]`` and save <stem>_metrics.json and <stem>_captions.json.

    Shared by our decoders, the baseline and the benchmark (benchmark.py), so all are scored the same way.
    """
    from pycocoevalcap.cider.cider import Cider

    from src.captioning.metrics import caption_metrics

    metrics = caption_metrics(references, generated)
    metrics.update(info)
    refs = {i: group for i, group in enumerate(references)}
    per_image = Cider().compute_score(refs, {i: [g or "<empty>"] for i, g in enumerate(generated)})[1]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{stem}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    rows = [{"photo": int(indices[i]), "generated": generated[i], "cider": float(per_image[i]),
             "references": references[i]} for i in range(len(generated))]
    (directory / f"{stem}_captions.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"{info.get('model', stem)} on {info.get('split', '')} ({metrics['images']} photos, "
          f"{info.get('method', '')}): BLEU-1 {metrics['bleu1']:.3f}  BLEU-4 {metrics['bleu4']:.3f}  "
          f"METEOR {metrics['meteor'] if metrics['meteor'] is None else round(metrics['meteor'], 3)}  "
          f"ROUGE-L {metrics['rouge_l']:.3f}  CIDEr {metrics['cider']:.3f}  "
          f"distinct {metrics['distinct_captions']:.1%}  -> {directory}")
    return metrics, rows


def save_examples(directory: PathLike, stem: str, source: str, rows: list[dict[str, Any]]) -> dict[str, list[int]]:
    """<stem>_best.png and <stem>_worst.png: the photos with the highest / lowest per-image CIDEr."""
    from src.captioning.visualize import save_caption_examples

    order = sorted(range(len(rows)), key=lambda i: rows[i]["cider"])
    picks = {"best": order[-EXAMPLES:][::-1], "worst": order[:EXAMPLES]}
    for kind, chosen in picks.items():
        images = _photos(source, [rows[i]["photo"] for i in chosen])
        save_caption_examples(Path(directory) / f"{stem}_{kind}.png", images, [rows[i]["generated"] for i in chosen],
                              [rows[i]["references"] for i in chosen],
                              [f"photo #{rows[i]['photo']}  CIDEr {rows[i]['cider']:.2f}" for i in chosen])
    return picks


def evaluate_captioning(checkpoint_path: Optional[PathLike] = None, split: str = "test", beam_size: int = 3,
                        features_dir: PathLike = FEATURES_DIR, output_dir: Optional[PathLike] = None,
                        device: str = "auto", figures: bool = True, descriptions=None) -> dict[str, Any]:
    """Generate a caption for every photo of ``split`` and score it against the human references.

    ``checkpoint_path=None`` scores the baseline: the most common training caption for every photo.
    Writes <split>_<method>_metrics.json and _captions.json (and example / attention figures) next to
    the checkpoint, or to outputs/captioning/baseline/.
    """
    from src.captioning.generate import beam_search, generate_captions
    from src.captioning.metrics import most_common_caption
    from src.captioning.train import load_caption_model
    from src.captioning.visualize import save_attention_map
    from src.training.train import resolve_device

    device = resolve_device(device)
    descriptions = descriptions if descriptions is not None else data.load_descriptions()
    if checkpoint_path is None:
        vocab, decoder = Vocabulary.load(), None
        directory, method, name = Path(output_dir or BASELINE_DIR), "baseline", "most common training caption"
    else:
        decoder, vocab, checkpoint = load_caption_model(checkpoint_path, device)
        directory = Path(output_dir or Path(checkpoint_path).parent)
        method, name = _method(beam_size), f"{checkpoint['config']['decoder']} decoder ({checkpoint_path})"
    photos = data.caption_dataset(split, features_dir, vocab, descriptions)

    if decoder is None:
        caption = most_common_caption(_training_descriptions(descriptions))
        generated = [caption] * len(photos)
    else:
        ids = generate_captions(decoder, photos.features, vocab.start_id, vocab.end_id, beam_size, device=device)
        generated = [vocab.decode(row) for row in ids]

    stem = f"{split}_{method}"
    metrics, rows = score_captions(photos.references, generated, photos.indices, directory, stem,
                                   {"split": split, "method": method,
                                    "beam_size": beam_size if decoder else None, "model": name})

    if figures and decoder is not None:
        try:
            picks = save_examples(directory, stem, photos.source, rows)
            if decoder.uses_attention:
                for i in picks["best"][:2]:
                    ids, alphas = beam_search(decoder, photos.features[i].float().to(device), vocab.start_id,
                                              vocab.end_id, beam_size)
                    words = [vocab.itos[w] for w in ids]
                    image = _photos(photos.source, [photos.indices[i]])[0]
                    save_attention_map(directory / f"{stem}_attention_{photos.indices[i]}.png", image, words,
                                       alphas.cpu(), photos.image_size)
        except Exception as error:  # noqa: BLE001 - figures need the photos; scores are already saved
            print(f"Figures skipped ({type(error).__name__}: {error})")
    return metrics


# ----- inference on new photos (step 5) --------------------------------------------------------

def predict_captioning(checkpoint_path: PathLike, image_paths, encoder_checkpoint: Optional[PathLike] = None,
                       beam_size: int = 3, output_dir: PathLike = "outputs/captioning/predictions",
                       device: str = "auto") -> list[str]:
    """Caption any photo: frozen encoder -> 49 region features -> decoder. Saves an attention map per photo."""
    from PIL import Image

    from src.captioning.generate import beam_search
    from src.captioning.train import load_caption_model
    from src.captioning.visualize import save_attention_map
    from src.colorization.encoder import load_encoder
    from src.data.transforms import build_eval_transform
    from src.training.train import resolve_device

    device = resolve_device(device)
    decoder, vocab, checkpoint = load_caption_model(checkpoint_path, device)
    extra = checkpoint.get("extra") or {}
    encoder_checkpoint = encoder_checkpoint or (extra.get("encoder") or {}).get("checkpoint")
    if not encoder_checkpoint:
        raise ValueError("Pass --encoder-checkpoint (the Milestone 1 best.pt the features were made with)")
    image_size = extra.get("image_size", 224)
    encoder = load_encoder(encoder_checkpoint).freeze().to(device).eval()
    transform = build_eval_transform(image_size)
    captions = []
    for path in map(Path, image_paths):
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        with torch.no_grad():
            grid = encoder(transform(image).unsqueeze(0).to(device))[-1]
        features = grid.flatten(2).transpose(1, 2)[0]
        ids, alphas = beam_search(decoder, features, vocab.start_id, vocab.end_id, beam_size)
        caption = vocab.decode(ids)
        captions.append(caption)
        print(f"{path}: {caption}")
        if alphas is not None:
            target = save_attention_map(Path(output_dir) / f"{path.stem}_attention.png", image,
                                        [vocab.itos[w] for w in ids], alphas.cpu(), image_size)
            print(f"  attention map -> {target}")
    return captions
