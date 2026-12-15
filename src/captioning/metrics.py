"""Step 5b of captioning: score generated captions against the human references.

Every generated caption is compared with ALL of its photo's human captions (about 10): there are
many correct ways to describe a bird, and matching any of them counts. The scores use the standard
captioning toolkit (pycocoevalcap, the MS-COCO caption evaluation code), on the cleaned lowercase
text of both sides.

    BLEU-n   share of the caption's n-word sequences (n = 1..4) that appear in a reference, with a
             penalty for captions shorter than the references. BLEU-1 = right words, BLEU-4 = right
             4-word phrases (fluency and word order). 0 to 1.
    METEOR   matches words also through stems and synonyms, balances precision and recall, and
             penalizes scrambled order. NLTK's version (needs its WordNet data, else it is skipped), so
             every model is scored by the same implementation on every machine. The Java version
             (pycocoevalcap) is used only with CAPTION_METEOR=java: its subprocess can hang on
             thousands of captions (seen on Colab). 0 to 1.
    ROUGE-L  longest common subsequence with the best reference (F-measure). 0 to 1.
    CIDEr    n-gram agreement weighted by TF-IDF over the whole test set: words that every caption
             uses ("this", "bird", "has") count little, distinctive ones ("vermilion", "crest") count a
             lot. Designed for captioning; about 0 to 10 (x100 in many papers).
"""

from __future__ import annotations

import os
import shutil
from collections import Counter
from typing import Sequence

from src.data.captions import preprocess_description


def _meteor(references: dict, hypotheses: dict) -> tuple[float | None, str]:
    if os.environ.get("CAPTION_METEOR") == "java" and shutil.which("java"):
        try:
            from pycocoevalcap.meteor.meteor import Meteor
            return float(Meteor().compute_score(references, hypotheses)[0]), "pycocoevalcap (Java)"
        except Exception:  # noqa: BLE001 - fall back to NLTK below
            pass
    try:
        from nltk.translate.meteor_score import meteor_score
        scores = [meteor_score([r.split() for r in references[key]], hypotheses[key][0].split())
                  for key in references]
        return sum(scores) / len(scores), "nltk"
    except LookupError:
        return None, "skipped (no Java and no NLTK WordNet data)"


def caption_metrics(references: Sequence[Sequence[str]], hypotheses: Sequence[str]) -> dict:
    """Corpus scores of hypotheses[i] against references[i] (lists of sentences)."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    if len(references) != len(hypotheses):
        raise ValueError(f"{len(references)} reference lists but {len(hypotheses)} captions")
    refs = {i: [r if r else "<empty>" for r in group] for i, group in enumerate(references)}
    hyps = {i: [h if h else "<empty>"] for i, h in enumerate(hypotheses)}
    bleu, _ = Bleu(4).compute_score(refs, hyps, verbose=0)
    meteor, meteor_source = _meteor(refs, hyps)
    words = [h.split() for h in hypotheses]
    return {
        "bleu1": bleu[0], "bleu2": bleu[1], "bleu3": bleu[2], "bleu4": bleu[3],
        "meteor": meteor, "meteor_source": meteor_source,
        "rouge_l": float(Rouge().compute_score(refs, hyps)[0]),
        "cider": float(Cider().compute_score(refs, hyps)[0]),
        "images": len(hypotheses),
        "mean_length": sum(map(len, words)) / max(len(words), 1),
        "distinct_captions": len(set(hypotheses)) / max(len(hypotheses), 1),   # 1.0 = every caption different
        "vocabulary_used": len({w for ws in words for w in ws}),
    }


def most_common_caption(train_descriptions: Sequence[str]) -> str:
    """The most frequent cleaned training caption: the 'say the same thing for every bird' baseline."""
    counts = Counter(" ".join(tokens) for description in train_descriptions
                     for tokens in preprocess_description(description, train=True))
    return counts.most_common(1)[0][0]
