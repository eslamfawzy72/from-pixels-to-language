"""Generation, metrics, evaluation and prediction on fake data (no download)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

from src import cli
from src.captioning import dataset as data
from src.captioning import task
from src.captioning.decoder import build_decoder
from src.captioning.generate import beam_search, generate_captions
from src.captioning.metrics import caption_metrics, most_common_caption
from src.captioning.tests.test_training import descriptions, write_features
from src.captioning.train import CaptionConfig
from src.data.captions import Vocabulary
from src.models.pretrained import resnet18_pretrained
from src.training.checkpoint import save_checkpoint

VOCAB = Vocabulary.load()
SMALL = {"embed_dim": 16, "hidden_dim": 32, "project_dim": 16, "attention_dim": 8, "dropout": 0.0}


def small_decoder(name: str, feature_dim: int = 16):
    torch.manual_seed(0)
    kwargs = CaptionConfig(decoder=name, **SMALL).decoder_kwargs()  # the plain LSTM has no attention_dim
    return build_decoder(name, len(VOCAB), feature_dim=feature_dim, pad_id=VOCAB.pad_id, **kwargs).eval()


def save_caption_checkpoint(path: Path, decoder, name: str, feature_dim: int, encoder: dict, image_size: int = 64):
    config = CaptionConfig(decoder=name, **SMALL).to_dict()
    extra = {"vocab": VOCAB.itos, "encoder": encoder, "feature_dim": feature_dim, "image_size": image_size}
    return save_checkpoint(path, decoder, None, 1, {"val_loss": 1.0}, config, extra)


class TestGeneration(unittest.TestCase):
    def test_beam_of_one_is_greedy(self) -> None:
        features = torch.rand(3, 4, 16)
        for name in ("lstm", "attention"):
            with self.subTest(name=name):
                decoder = small_decoder(name)
                greedy = generate_captions(decoder, features, VOCAB.start_id, VOCAB.end_id, beam_size=1, max_length=8)
                for image, expected in zip(features, greedy):
                    ids, _ = beam_search(decoder, image, VOCAB.start_id, VOCAB.end_id, beam_size=1, max_length=8)
                    cut = expected[:expected.index(VOCAB.end_id) + 1] if VOCAB.end_id in expected else expected
                    self.assertEqual(ids, cut)

    def test_beam_returns_attention_per_word(self) -> None:
        decoder = small_decoder("attention")
        ids, alphas = beam_search(decoder, torch.rand(4, 16), VOCAB.start_id, VOCAB.end_id, beam_size=3, max_length=6)
        self.assertEqual(tuple(alphas.shape), (len(ids), 4))
        self.assertTrue(torch.allclose(alphas.sum(1), torch.ones(len(ids)), atol=1e-5))


class TestMetrics(unittest.TestCase):
    def test_perfect_and_wrong_captions(self) -> None:
        refs = [["a red bird with black wings", "a small red bird"], ["a grey bird with a long tail"]]
        perfect = caption_metrics(refs, ["a red bird with black wings", "a grey bird with a long tail"])
        self.assertAlmostEqual(perfect["bleu4"], 1.0, places=3)
        self.assertAlmostEqual(perfect["rouge_l"], 1.0, places=3)
        wrong = caption_metrics(refs, ["the sky is blue today", "the sky is blue today"])
        self.assertLess(wrong["bleu1"], perfect["bleu1"])
        self.assertLess(wrong["cider"], perfect["cider"])
        self.assertEqual((wrong["distinct_captions"], perfect["distinct_captions"]), (0.5, 1.0))

    def test_most_common_caption(self) -> None:
        texts = ["a red bird\nthis bird is red", "this bird is red\na small bird", "this bird is red"]
        self.assertEqual(most_common_caption(texts), "this bird is red")


class TestEvaluateAndPredict(unittest.TestCase):
    def test_cli_evaluate_model_and_baseline(self) -> None:
        texts = {"train": descriptions(11), "test": descriptions(2)}
        fake_photos = lambda source, indices: [Image.new("RGB", (60, 40), (90, 120, 30)) for _ in indices]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(data, "load_descriptions", lambda: texts), \
                mock.patch.object(task, "_photos", fake_photos), \
                mock.patch("src.data.splits.load_split", lambda *a, **k: {"train": list(range(8)), "val": [8, 9, 10]}):
            tmp = Path(tmp)
            write_features(tmp / "features")
            for name in ("attention", "lstm"):
                with self.subTest(decoder=name):
                    checkpoint = save_caption_checkpoint(tmp / name / "best.pt", small_decoder(name), name, 16, {})
                    cli.main(["evaluate", "--task", "captioning", "--checkpoint", str(checkpoint), "--split", "test",
                              "--beam-size", "2", "--features-dir", str(tmp / "features"), "--device", "cpu"])
                    metrics = json.loads((tmp / name / "test_beam2_metrics.json").read_text())
                    self.assertEqual(metrics["images"], 2)
                    for key in ("bleu1", "bleu4", "rouge_l", "cider", "meteor_source"):
                        self.assertIn(key, metrics)
                    captions = json.loads((tmp / name / "test_beam2_captions.json").read_text())
                    self.assertEqual(len(captions), 2)
                    self.assertTrue((tmp / name / "test_beam2_best.png").is_file())
                    if name == "attention":
                        self.assertTrue(list((tmp / name).glob("test_beam2_attention_*.png")))

            with mock.patch.object(task, "BASELINE_DIR", tmp / "baseline"):
                cli.main(["evaluate", "--task", "captioning", "--baseline", "--split", "test",
                          "--features-dir", str(tmp / "features"), "--device", "cpu"])
            baseline = json.loads((tmp / "baseline" / "test_baseline_captions.json").read_text())
            self.assertEqual(len({row["generated"] for row in baseline}), 1)  # the same caption for every photo

    def test_cli_predict_on_a_new_photo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            encoder = save_checkpoint(tmp / "cls.pt", resnet18_pretrained(10, pretrained=False),
                                      config={"model_name": "resnet18_pretrained", "num_classes": 10})
            checkpoint = save_caption_checkpoint(tmp / "best.pt", small_decoder("attention", feature_dim=512),
                                                 "attention", 512, {"checkpoint": str(encoder)})
            photo = tmp / "bird.jpg"
            Image.fromarray(np.random.default_rng(0).integers(0, 256, (50, 80, 3), dtype=np.uint8)).save(photo)
            cli.main(["predict", "--task", "captioning", "--checkpoint", str(checkpoint), "--image", str(photo),
                      "--beam-size", "2", "--output-dir", str(tmp / "pred"), "--device", "cpu"])
            self.assertTrue((tmp / "pred" / "bird_attention.png").is_file())

    def test_benchmark_uses_the_same_references_and_metrics(self) -> None:
        from src.captioning.benchmark import evaluate_benchmark

        texts = {"train": descriptions(11), "test": descriptions(3)}
        photos = [{"image": Image.new("L", (60, 40), 128)} for _ in range(3)]  # grayscale on purpose
        seen = []

        def fake_blip(images):
            seen.extend(image.mode for image in images)
            return ["A Bird, sitting on a branch!"] * len(images)

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(task, "_photos", lambda source, indices: [Image.new("RGB", (60, 40))] * len(indices)):
            metrics = evaluate_benchmark("blip", split="test", batch_size=2, output_dir=tmp, device="cpu",
                                         descriptions=texts, datasets=(photos, photos), captioner=fake_blip)
            rows = json.loads((Path(tmp) / "test_blip_captions.json").read_text())
            self.assertEqual(metrics["images"], 3)
            self.assertEqual([row["generated"] for row in rows], ["a bird sitting on a branch"] * 3)  # cleaned
            expected = data.CaptionEvalDataset(torch.zeros(3, 1, 1), texts["test"]).references
            self.assertEqual([row["references"] for row in rows], expected)  # same answer keys as our decoders
            self.assertTrue((Path(tmp) / "test_blip_best.png").is_file())
        self.assertEqual(len(seen), 3)

    def test_evaluate_needs_checkpoint_or_baseline(self) -> None:
        with self.assertRaises(SystemExit):
            cli.main(["evaluate", "--task", "captioning"])
        with self.assertRaises(SystemExit):
            cli.main(["evaluate", "--task", "captioning", "--baseline", "--benchmark", "blip"])


if __name__ == "__main__":
    unittest.main()
