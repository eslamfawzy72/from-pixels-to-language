"""Benchmark: an open-source captioning model on our test photos, scored exactly like our decoders.

BLIP (Li et al., 2022, "Bootstrapping Language-Image Pre-training") is used as it is, without training on
CUB (zero-shot). To keep the comparison fair, it gets
    the same photos      (the same split and photo order as our feature files),
    the same references  (the same ~10 human captions per photo, cleaned with the same rules),
    the same cleaning    (its captions go through captions.py clean_caption, like the references),
    the same decoding    (beam search, 3 beams by default, like our final model),
    the same metrics     (task.score_captions, the function our decoders are scored with).
BLIP reads the photos themselves (it has its own image encoder), so no feature files are needed.

``--prompt "this bird has"`` starts every BLIP caption with those words (BLIP's conditional captioning).
It shows how much of the gap is only the CUB writing style.

    python -m src.cli evaluate --task captioning --benchmark blip --split test
    python -m src.cli evaluate --task captioning --benchmark blip --split test --prompt "this bird has"
    python -m src.cli evaluate --task captioning --benchmark blip --split test --limit 200   # quick check on CPU
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import torch

from src.captioning import dataset as data
from src.captioning.features import SOURCE, split_indices
from src.data.captions import clean_caption, preprocess_description

PathLike = Union[str, Path]
BENCHMARK_DIR = Path("outputs/captioning/benchmark")
BENCHMARKS = {"blip": "Salesforce/blip-image-captioning-base"}
MAX_NEW_TOKENS = 30


def blip_captioner(model_name: str = BENCHMARKS["blip"], beam_size: int = 3, prompt: Optional[str] = None,
                   device: Union[str, torch.device] = "cpu") -> Callable[[Sequence], list[str]]:
    """A function: list of PIL photos -> list of BLIP captions (raw text)."""
    from transformers import BlipForConditionalGeneration, BlipProcessor

    device = torch.device(device)
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name).to(device).eval()

    @torch.no_grad()
    def caption(images: Sequence) -> list[str]:
        images = [image.convert("RGB") for image in images]  # a few CUB photos are grayscale
        text = [prompt] * len(images) if prompt else None
        inputs = processor(images=images, text=text, return_tensors="pt").to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            ids = model.generate(**inputs, num_beams=beam_size, max_new_tokens=MAX_NEW_TOKENS)
        return processor.batch_decode(ids, skip_special_tokens=True)

    return caption


def _photo_stream(source: str, indices: Sequence[int], batch_size: int, datasets=None):
    """Batches of PIL photos, read one batch at a time (all 5,794 test photos would not fit in memory)."""
    if datasets is None:
        from src.data.data_loader import load_cub_dataset
        datasets = load_cub_dataset()
    hf = dict(zip(("train", "test"), datasets))[source]
    for start in range(0, len(indices), batch_size):
        yield [hf[int(i)]["image"] for i in indices[start:start + batch_size]]


def evaluate_benchmark(name: str = "blip", split: str = "test", beam_size: int = 3, prompt: Optional[str] = None,
                       model_name: Optional[str] = None, limit: Optional[int] = None, batch_size: int = 32,
                       output_dir: Optional[PathLike] = None, device: str = "auto", figures: bool = True,
                       descriptions=None, datasets=None, captioner=None) -> dict[str, Any]:
    """Caption every photo of ``split`` with an open-source model and score it with our metrics.

    Writes <split>_<name>[_prompt]_metrics.json, _captions.json and best / worst figures to
    outputs/captioning/benchmark/. ``limit`` keeps only the first photos (for a quick run on CPU).
    ``descriptions``, ``datasets`` and ``captioner`` replace the CUB download and BLIP (used by the tests).
    """
    from src.captioning.task import save_examples, score_captions
    from src.training.train import resolve_device

    if name not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark {name!r}; choose from {', '.join(BENCHMARKS)}")
    device = resolve_device(device)
    model_name = model_name or BENCHMARKS[name]
    descriptions = descriptions if descriptions is not None else data.load_descriptions()
    source = SOURCE[split]
    indices = split_indices(split, len(descriptions["test"]))[:limit]
    references = [[" ".join(tokens) for tokens in preprocess_description(descriptions[source][i], train=False)]
                  for i in indices]  # exactly as CaptionEvalDataset cleans them for our decoders

    captioner = captioner or (blip_captioner(model_name, beam_size, prompt, device) if name == "blip" else None)
    generated, start = [], time.perf_counter()
    for batch in _photo_stream(source, indices, batch_size, datasets):
        generated += [clean_caption(text) for text in captioner(batch)]
        print(f"  {len(generated)}/{len(indices)} photos ({time.perf_counter() - start:.0f}s)", flush=True)

    method = name + ("_prompt" if prompt else "")
    directory = Path(output_dir or BENCHMARK_DIR)
    stem = f"{split}_{method}"
    metrics, rows = score_captions(references, generated, indices, directory, stem, {
        "split": split, "method": method, "beam_size": beam_size, "prompt": prompt,
        "model": f"{model_name} (zero-shot, not trained on CUB)"})
    if figures:
        try:
            save_examples(directory, stem, source, rows)
        except Exception as error:  # noqa: BLE001 - the scores are already saved
            print(f"Figures skipped ({type(error).__name__}: {error})")
    return metrics
