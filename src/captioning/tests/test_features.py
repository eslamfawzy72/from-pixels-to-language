"""Feature extraction on fake images with a random encoder (no download, no GPU)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.captioning.features import extract_all, extract_features, load_features, split_indices
from src.colorization.encoder import ResNetEncoder, load_encoder
from src.data.transforms import build_eval_transform
from src.models.pretrained import resnet18_pretrained
from src.training.checkpoint import save_checkpoint

SIZE = 64  # ResNet layer4 at 64 x 64 is a 2 x 2 grid


def fake_split(count: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    images = [Image.fromarray(rng.integers(0, 256, (40 + 7 * i, 60, 3), dtype=np.uint8)) for i in range(count)]
    images[1] = images[1].convert("L")  # a grayscale photo is kept for captioning
    return [{"image": image} for image in images]


class TestExtractFeatures(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.encoder = ResNetEncoder(resnet18_pretrained(10, pretrained=False)).freeze()
        self.images = fake_split(5, seed=0)

    def test_shape_dtype_and_values(self) -> None:
        features = extract_features(self.encoder, self.images, [0, 2, 4, 1], SIZE, batch_size=3, num_workers=0)
        self.assertEqual(tuple(features.shape), (4, 4, 512))  # 4 images, 2 x 2 regions, 512 channels
        self.assertEqual(features.dtype, torch.float16)
        # Row 1 of the output is image 2: compare with running the encoder directly
        image = build_eval_transform(SIZE)(self.images[2]["image"]).unsqueeze(0)
        with torch.no_grad():
            expected = self.encoder.eval()(image)[-1].flatten(2).transpose(1, 2)[0]
        self.assertTrue(torch.allclose(features[1].float(), expected, atol=1e-2, rtol=1e-2))

    def test_deterministic(self) -> None:
        first = extract_features(self.encoder, self.images, range(5), SIZE, num_workers=0)
        second = extract_features(self.encoder.train(), self.images, range(5), SIZE, num_workers=0)
        self.assertTrue(torch.equal(first, second))  # extract_features puts the encoder in eval mode

    def test_split_indices(self) -> None:
        split_file = {"train": [0, 2, 3], "val": [1]}
        self.assertEqual(split_indices("train", 9, split_file), [0, 2, 3])
        self.assertEqual(split_indices("val", 9, split_file), [1])
        self.assertEqual(split_indices("test", 4, split_file), [0, 1, 2, 3])


class TestExtractAll(unittest.TestCase):
    def test_files_for_every_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            checkpoint = save_checkpoint(tmp / "cls.pt", resnet18_pretrained(10, pretrained=False),
                                         config={"model_name": "resnet18_pretrained", "num_classes": 10})
            datasets = (fake_split(6, seed=1), fake_split(3, seed=2))
            paths = extract_all(checkpoint, tmp / "features", image_size=SIZE, batch_size=4, num_workers=0,
                                device="cpu", datasets=datasets, split_file={"train": [0, 1, 2, 5], "val": [3, 4]})
            sizes = {}
            for split, path in paths.items():
                data = load_features(path)
                sizes[split] = len(data["features"])
                self.assertEqual(data["grid"], [2, 2])
                self.assertEqual(data["encoder"]["model_name"], "resnet18_pretrained")
            self.assertEqual(sizes, {"train": 4, "val": 2, "test": 3})
            self.assertEqual(load_features(paths["val"])["indices"], [3, 4])

            # Same features as the encoder used directly; a second run keeps the existing files
            encoder = load_encoder(checkpoint)
            direct = extract_features(encoder, datasets[1], range(3), SIZE, num_workers=0)
            self.assertTrue(torch.equal(load_features(paths["test"])["features"], direct))
            before = paths["test"].stat().st_mtime_ns
            extract_all(checkpoint, tmp / "features", splits=["test"], image_size=SIZE, num_workers=0,
                        device="cpu", datasets=datasets, split_file={"train": [], "val": []})
            self.assertEqual(paths["test"].stat().st_mtime_ns, before)


if __name__ == "__main__":
    unittest.main()
