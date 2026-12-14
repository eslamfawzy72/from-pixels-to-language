"""Step 2 of captioning: attach the captions to the saved image features.

Step 1 saved one "sheet" of numbers per photo (features [49, 2048], see features.py) but no words.
This module joins each sheet with its photo's captions.

Training (CaptionTrainDataset), one item per caption:
    photo's captions --clean (captions.py rules)--> --encode (vocabulary)--> 32 ids
        <start> this bird is brown with a lighter brown crest <end> <pad> ...
    item = (features [49, 2048],  inputs = ids[:-1],  targets = ids[1:])
                                  <start> this bird ...   this bird is ...
The inputs and targets are the same caption shifted by one: at every position the decoder sees the
true words so far and learns to predict the next one (teacher forcing). A photo with 10 captions
gives 10 items that all point at the same feature row; the features are never copied.

Validation / test (CaptionEvalDataset), one item per photo:
    item = (features [49, 2048], row)   and   references[row] = all of its human captions
References are cleaned but never filtered (train=False), so the answer keys do not depend on
training choices. A generated caption is scored against all of them.

Usage:
    train_set = caption_dataset("train")          # ~49,680 (features, inputs, targets) items
    val_set = caption_dataset("val")              # 899 photos, val_set.references[i] = list of sentences
    python -m src.captioning.dataset              # prints the counts and one decoded example
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

import torch
from torch.utils.data import DataLoader, Dataset

from src.captioning.features import FEATURES_DIR, SOURCE, load_features
from src.data.captions import MAX_LENGTH, Vocabulary, preprocess_description

PathLike = Union[str, Path]


def load_descriptions() -> dict[str, list[str]]:
    """The raw ``description`` text of every photo, per Hugging Face split (text column only: fast)."""
    from src.data.data_loader import load_cub_dataset

    train, test = load_cub_dataset()
    return {"train": list(train["description"]), "test": list(test["description"])}


class CaptionTrainDataset(Dataset):
    """One (features, inputs, targets) item per training caption."""

    def __init__(self, features: torch.Tensor, descriptions: Sequence[str], vocab: Vocabulary,
                 max_length: int = MAX_LENGTH) -> None:
        """
        Args:
            features: [N, regions, channels] (float16 from step 1); row n belongs to descriptions[n].
            descriptions: the raw description text of each feature row's photo.
        """
        if len(features) != len(descriptions):
            raise ValueError(f"{len(features)} feature rows but {len(descriptions)} descriptions")
        self.features = features
        self.vocab = vocab
        rows, ids = [], []
        for row, description in enumerate(descriptions):
            for tokens in preprocess_description(description, train=True):
                rows.append(row)
                ids.append(vocab.encode(tokens, max_length=max_length))
        self.rows = torch.tensor(rows, dtype=torch.long)
        self.ids = torch.tensor(ids, dtype=torch.long).view(-1, max_length)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids = self.ids[i]
        return self.features[self.rows[i]].float(), ids[:-1], ids[1:]


class CaptionEvalDataset(Dataset):
    """One (features, row) item per photo; ``references[row]`` holds its human captions."""

    def __init__(self, features: torch.Tensor, descriptions: Sequence[str]) -> None:
        if len(features) != len(descriptions):
            raise ValueError(f"{len(features)} feature rows but {len(descriptions)} descriptions")
        self.features = features
        self.references: list[list[str]] = [
            [" ".join(tokens) for tokens in preprocess_description(description, train=False)]
            for description in descriptions]

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        return self.features[i].float(), i


def caption_dataset(split: str, features_dir: PathLike = FEATURES_DIR, vocab: Optional[Vocabulary] = None,
                    descriptions: Optional[dict[str, list[str]]] = None, max_length: int = MAX_LENGTH,
                    pairs: Optional[bool] = None):
    """(features, inputs, targets) pairs, or (features, row) photos with references.

    By default "train" gives pairs and "val" / "test" give photos with references. ``pairs=True`` on
    "val" gives the validation pairs used for the validation loss during training.
    ``descriptions`` replaces the CUB download (used by the tests).
    """
    data = load_features(Path(features_dir) / f"{split}.pt")
    descriptions = descriptions if descriptions is not None else load_descriptions()
    texts = [descriptions[data["source"]][i] for i in data["indices"]]
    if pairs if pairs is not None else split == "train":
        dataset = CaptionTrainDataset(data["features"], texts, vocab or Vocabulary.load(), max_length)
    else:
        dataset = CaptionEvalDataset(data["features"], texts)
    dataset.indices = data["indices"]  # photo index (in its Hugging Face split) of every feature row
    dataset.encoder = data["encoder"]
    dataset.image_size = data["image_size"]
    dataset.source = data["source"]
    return dataset


def caption_loader(dataset: Dataset, batch_size: int = 64, shuffle: bool = False, seed: int = 42,
                   num_workers: int = 0) -> DataLoader:
    """DataLoader over a caption dataset. Features are already in memory, so workers are rarely needed."""
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())


if __name__ == "__main__":
    vocab = Vocabulary.load()
    descriptions = load_descriptions()
    train = caption_dataset("train", vocab=vocab, descriptions=descriptions)
    print(f"train: {len(train.features)} photos, {len(train)} (features, caption) pairs, "
          f"vocabulary {len(vocab)} words")
    features, inputs, targets = train[0]
    print(f"item 0: photo #{train.indices[int(train.rows[0])]}, features {tuple(features.shape)}, "
          f"inputs {tuple(inputs.shape)}, targets {tuple(targets.shape)}")
    print("  sees:    ", " ".join(vocab.itos[i] for i in inputs.tolist()[:14]), "...")
    print("  predicts:", " ".join(vocab.itos[i] for i in targets.tolist()[:14]), "...")
    for split in ("val", "test"):
        dataset = caption_dataset(split, vocab=vocab, descriptions=descriptions)
        counts = [len(r) for r in dataset.references]
        print(f"{split}: {len(dataset)} photos, {sum(counts)} reference captions "
              f"({min(counts)}-{max(counts)} per photo)")
        print(f"  photo #{dataset.indices[0]} references: {dataset.references[0][:2]} ...")
