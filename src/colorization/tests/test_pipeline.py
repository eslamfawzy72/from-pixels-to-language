"""End to end through the CLI on fake data: train -> evaluate -> gray baseline -> predict -> Stage B.

The real loaders need the CUB download, so ``get_colorization_dataloaders`` is replaced by tiny
random pairs, and the encoder comes from a random ResNet-18 "classification" checkpoint.
The scores produced here are meaningless; the test checks that every step runs and writes its files.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src import cli
from src.colorization import dataset as data
from src.models.pretrained import resnet18_pretrained
from src.training.checkpoint import save_checkpoint

SIZE = 64


class FakePairs(Dataset):
    def __init__(self, count: int, seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.items = [(torch.randn(3, SIZE, SIZE, generator=generator),
                       torch.rand(2, SIZE, SIZE, generator=generator) - 0.5,
                       torch.rand(1, SIZE, SIZE, generator=generator) * 100) for _ in range(count)]
        self.indices = list(range(count))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        return self.items[i]


def fake_loaders(batch_size=4, **_):
    return tuple(DataLoader(FakePairs(n, seed), batch_size=batch_size) for n, seed in ((8, 0), (4, 1), (4, 2)))


class TestColorizationPipeline(unittest.TestCase):
    def test_cli_train_evaluate_baseline_predict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(data, "get_colorization_dataloaders",
                                                                     fake_loaders):
            tmp = Path(tmp)
            encoder_ckpt = save_checkpoint(tmp / "cls.pt", resnet18_pretrained(10, pretrained=False),
                                           config={"model_name": "resnet18_pretrained", "num_classes": 10})
            config = {"train": {"encoder_checkpoint": str(encoder_ckpt), "epochs": 2, "batch_size": 4,
                                "warmup_epochs": 0, "device": "cpu", "amp": False},
                      "data": {"num_workers": 0, "image_size": SIZE},
                      "output": {"dir": str(tmp / "runs"), "run_name": "option_a"},
                      "tracking": {"enabled": False}}
            config_path = tmp / "colorization.yaml"
            config_path.write_text(json.dumps(config), encoding="utf-8")

            cli.main(["train", "--task", "colorization", "--config", str(config_path)])
            run = tmp / "runs" / "option_a"
            for name in ("best.pt", "last.pt", "history.json", "curves.png"):
                self.assertTrue((run / name).is_file(), name)
            history = json.loads((run / "history.json").read_text())
            self.assertEqual(len(history["history"]), 2)

            cli.main(["evaluate", "--task", "colorization", "--checkpoint", str(run / "best.pt"),
                      "--split", "val", "--num-workers", "0", "--device", "cpu"])
            metrics = json.loads((run / "val_metrics.json").read_text())
            self.assertEqual(metrics["images"], 4)
            self.assertTrue((run / "val_examples.png").is_file())

            with mock.patch("src.colorization.task.BASELINE_DIR", tmp / "baseline"):
                cli.main(["evaluate", "--task", "colorization", "--baseline", "--split", "test",
                          "--num-workers", "0", "--device", "cpu"])
            self.assertTrue((tmp / "baseline" / "test_metrics.json").is_file())

            photo = tmp / "bird.jpg"
            Image.fromarray(np.random.default_rng(0).integers(0, 256, (90, 130, 3), dtype=np.uint8)).save(photo)
            cli.main(["predict", "--task", "colorization", "--checkpoint", str(run / "best.pt"),
                      "--image", str(photo), "--output-dir", str(tmp / "pred"), "--device", "cpu"])
            with Image.open(tmp / "pred" / "bird_colorized.png") as result:
                self.assertEqual(result.size, (130, 90))  # full original resolution

            # Stage B: continue from Option A with layer3 + layer4 unfrozen
            cli.main(["train", "--task", "colorization", "--config", str(config_path), "--run-name", "stage_b",
                      "--set", f"train.init_checkpoint={(run / 'best.pt').as_posix()}",
                      "--set", "train.trainable_stages=[layer3, layer4]", "--epochs", "1"])
            stage_b = torch.load(tmp / "runs" / "stage_b" / "best.pt", weights_only=True)
            self.assertEqual(stage_b["config"]["trainable_stages"], ["layer3", "layer4"])

    def test_evaluate_needs_checkpoint_or_baseline(self) -> None:
        with self.assertRaises(SystemExit):
            cli.main(["evaluate", "--task", "colorization"])


if __name__ == "__main__":
    unittest.main()
