"""Training loop and CLI on fake features and captions (no download, CPU, a few seconds)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from src import cli
from src.captioning import dataset as data
from src.captioning.features import save_features
from src.captioning.train import CaptionConfig, attention_coverage_penalty, load_caption_model

SPEC = {"model_name": "fake", "num_classes": 1, "model_kwargs": {}}
CAPTIONS = ["this bird has a red crown and black wings", "a small bird with a red head and black wings",
            "this bird is red with black wings", "a red bird with a short beak"]


def descriptions(count: int) -> list[str]:
    return ["\n".join(CAPTIONS[(i + k) % len(CAPTIONS)] for k in range(3)) for i in range(count)]


def write_features(directory: Path, counts=None) -> None:
    counts = counts or {"train": 8, "val": 3, "test": 2}
    torch.manual_seed(0)
    for split, count in counts.items():
        source = "test" if split == "test" else "train"
        offset = {"train": 0, "val": 8, "test": 0}[split]
        save_features(directory / f"{split}.pt", torch.rand(count, 4, 16).half(), list(range(offset, offset + count)),
                      split, 32, SPEC, (2, 2))
        assert source


class TestPenalty(unittest.TestCase):
    def test_coverage_penalty(self) -> None:
        alphas = torch.tensor([[[0.5, 0.5], [0.5, 0.5], [1.0, 0.0]]])   # 3 steps, 2 regions
        targets = torch.tensor([[5, 6, 0]])                                # last step is padding: ignored
        # coverage = [1.0, 1.0] -> penalty 0; counting the padding step would give [2, 1] -> 1
        self.assertAlmostEqual(attention_coverage_penalty(alphas, targets, pad_id=0).item(), 0.0)
        self.assertAlmostEqual(attention_coverage_penalty(alphas, torch.tensor([[5, 6, 7]]), 0).item(), 1.0)

    def test_config_checks(self) -> None:
        with self.assertRaises(ValueError):
            CaptionConfig(decoder="gru")
        with self.assertRaises(ValueError):
            CaptionConfig.from_dict({"learnig_rate": 1.0})


class TestTrainingRun(unittest.TestCase):
    def test_cli_trains_both_decoders(self) -> None:
        texts = {"train": descriptions(11), "test": descriptions(2)}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(data, "load_descriptions", lambda: texts):
            tmp = Path(tmp)
            write_features(tmp / "features")
            settings = {"train": {"features_dir": str(tmp / "features"), "encoder_checkpoint": None, "epochs": 6,
                                  "batch_size": 4, "learning_rate": 0.01, "warmup_epochs": 0, "dropout": 0.0,
                                  "embed_dim": 16, "hidden_dim": 32, "project_dim": 16, "attention_dim": 8,
                                  "device": "cpu", "early_stopping_patience": None},
                        "data": {"num_workers": 0}, "output": {"dir": str(tmp / "runs"), "run_name": None},
                        "tracking": {"enabled": False}}
            config_path = tmp / "captioning.yaml"
            config_path.write_text(json.dumps(settings), encoding="utf-8")
            for name in ("attention", "lstm"):
                with self.subTest(decoder=name):
                    cli.main(["train", "--task", "captioning", "--config", str(config_path),
                              "--set", f"train.decoder={name}", "--run-name", name])
                    run = tmp / "runs" / name
                    for file in ("best.pt", "last.pt", "history.json", "curves.png"):
                        self.assertTrue((run / file).is_file(), file)
                    history = json.loads((run / "history.json").read_text())["history"]
                    self.assertEqual(len(history), 6)
                    self.assertLess(history[-1]["train_cross_entropy"], history[0]["train_cross_entropy"])
                    self.assertEqual(len(history[-1]["samples"]), 3)

                    decoder, vocab, checkpoint = load_caption_model(run / "best.pt")
                    self.assertEqual(checkpoint["config"]["decoder"], name)
                    self.assertEqual(len(vocab), 1112)
                    ids, _ = decoder.greedy(torch.rand(2, 4, 16), vocab.start_id, vocab.end_id, max_length=10)
                    self.assertEqual(ids.shape[0], 2)

    def test_missing_features_need_an_encoder(self) -> None:
        from src.captioning.task import ensure_features
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                ensure_features(CaptionConfig(features_dir=tmp, encoder_checkpoint=None))

    def test_evaluate_not_ready_yet(self) -> None:
        with self.assertRaises(SystemExit):
            cli.main(["evaluate", "--task", "captioning", "--checkpoint", "x.pt"])


if __name__ == "__main__":
    unittest.main()
