# Captioning results (Task 2.2)

Our final captioning model is the **LSTM decoder with attention (Show, Attend and Tell) with beam search (3 beams)**, on the frozen Milestone 1 ResNet-50 encoder (`resnet50_pretrained`). On the 5,794 test photos it reaches **CIDEr 0.834 and BLEU-4 0.675**, against 0.405 and 0.576 for a baseline that writes the same caption for every photo. The plain LSTM decoder ignored the image and wrote one caption for all photos. The open-source BLIP captioner, run on the same photos without training on CUB, scores CIDEr 0.034 (0.163 when its captions start with "this bird has").

![CIDEr and BLEU-4 of every model on the test split](comparison.png)

## Results

Test split of CUB-200-2011 (5,794 photos, about 10 human captions each). All numbers are in `comparison.csv`; each model's full scores are in its `*_metrics.json`.

| Model | Decoding | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Words per caption | Different captions |
|---|---|---|---|---|---|---|---|---|
| Baseline: most common training caption | - | 0.874 | 0.576 | 0.691 | 0.706 | 0.405 | 12.0 | 1 |
| Plain LSTM (Show and Tell) | greedy | 0.879 | 0.397 | 0.627 | 0.583 | 0.204 | 16.0 | 1 |
| Plain LSTM (Show and Tell) | beam 3 | 0.874 | 0.576 | 0.691 | 0.706 | 0.405 | 12.0 | 1 |
| LSTM + attention | greedy | 0.900 | 0.500 | 0.609 | 0.622 | 0.460 | 13.5 | 1,365 |
| **LSTM + attention (final)** | **beam 3** | **0.922** | **0.675** | **0.744** | **0.753** | **0.834** | 12.1 | 214 |
| BLIP base, zero-shot (benchmark) | beam 3 | 0.432 | 0.074 | 0.218 | 0.322 | 0.034 | 8.1 | 1,449 |
| BLIP base, zero-shot, prompt "this bird has" | beam 3 | 0.452 | 0.196 | 0.369 | 0.476 | 0.163 | 6.8 | 615 |

**Metrics.** Every generated caption is compared with all human captions of its photo. BLEU-n: share of the caption's n-word sequences found in a reference, with a penalty for short captions. METEOR: word matches including stems and synonyms (NLTK implementation, used for every model). ROUGE-L: longest common word subsequence with the references. CIDEr: n-gram agreement weighted by TF-IDF, so words every caption uses ("this bird has") count little and distinctive ones ("red crown") count a lot; it is the main captioning metric. "Different captions" counts distinct sentences over the 5,794 photos and exposes models that ignore the image.

## Training

Both decoders were trained on cached encoder features (7 x 7 = 49 regions of 2,048 numbers per photo), on 5,091 training photos (about 50,000 captions), with teacher forcing, cross-entropy, AdamW (learning rate 4e-4), cosine schedule, dropout 0.5 and early stopping on validation loss (899 held-out photos). Settings are in `configs/captioning.yaml`; curves are in `attention/curves.png` and `lstm/curves.png`.

| Decoder | Trainable parameters | Best epoch | Validation loss | Validation perplexity | Time per epoch (Colab T4) |
|---|---|---|---|---|---|
| Plain LSTM | 4.0M | 20 of 20 | 1.883 | 6.57 | about 60 s |
| LSTM + attention | 5.6M | 12 (stopped at 16) | 1.757 | 5.80 | about 91 s |

## What the results show

**Attention is what makes the decoder use the image.** The plain LSTM sees the photo once, as the average of the 49 regions, used as its starting memory. It learned that one safe sentence lowers the loss more than guessing from that faded average, and wrote the same caption for every test photo with both decoding methods (with beam search, exactly the baseline caption, hence identical scores). The attention decoder takes a new weighted look at the regions for every word, so details such as a red head reach the word that needs them. See `examples.md` and the attention maps below.

**Beam search scores higher but is more generic.** Beam search keeps the 3 most probable partial captions and favours common phrasing: the final model uses mostly the template "this bird has wings that are [color] and has a [color] belly" (214 different captions), but picks the colors well (CIDEr 0.834). Greedy decoding writes 1,365 different, more detailed captions with more mistakes (CIDEr 0.460).

**BLEU alone would mislead.** The baseline already reaches BLEU-1 0.874 and BLEU-4 0.576 without looking at a photo, because CUB captions are formulaic and each photo has about 10 references. CIDEr and the count of different captions separate the models.

**Attention maps.** `attention/test_beam3_attention_2054.png` (a blue jay, "this bird has wings that are blue and has a white belly") shows the weights on the bird for "wings", "blue", "white" and "belly", and away from it for "this", "has" and "and", words the sentence alone predicts.

## Benchmark against BLIP

We ran an open-source model ourselves on our data (brief, Section 5.11): **BLIP base** (Salesforce/blip-image-captioning-base, Li et al., 2022), a Vision Transformer encoder with a 12-layer Transformer decoder, pretrained on web image-text pairs and fine-tuned for captioning on COCO. We did not train it on CUB (zero-shot).

**What matches.** Same 5,794 test photos in the same order, same human references cleaned by the same rules, BLIP's captions cleaned like the references, same decoding (beam search, 3 beams), same metric code (`score_captions` in `src/captioning/task.py`, NLTK METEOR for every model).

**What differs.** BLIP reads the photos at its own resolution with its own encoder, and it was never trained on CUB captions.

**Why BLIP scores much lower.** CUB annotators were asked to describe the bird's appearance ("this bird has a red crown and black wings"). BLIP describes the scene: its most common captions are "a small bird perched on a branch of a tree" (545 photos) and "a bird sitting on a branch" (326). Those are correct but share few words with the references, so CIDEr is near 0. Starting every caption with "this bird has" raises CIDEr about 5 times (0.034 to 0.163) and BLEU-4 about 2.6 times; for the red-headed woodpecker (photo #5516) BLIP goes from "a bird on a tree" to "this bird has a red head". Most of the gap is therefore style and vocabulary, not what the model sees. BLIP still trails because its captions stay short (6.8 words against about 12 in the references, so BLEU's brevity penalty applies) and it never learned CUB's birdwatching words (wingbars, primaries, superciliary). Our decoder learned both from about 50,000 CUB captions. A BLIP fine-tuned on CUB would very likely beat it; we did not try this.

## Limitations

- The final model's beam-search captions are template-like (214 different captions for 5,794 photos).
- The plain LSTM collapsed to one caption; we did not try remedies such as feeding the image at every step.
- The doubly stochastic attention penalty dominated the attention decoder's training loss (about 22.5 of about 24) and barely changed, because captions have fewer words than the 49 regions; a smaller weight (e.g. 0.1) is untested.
- METEOR is NLTK's implementation (Java is not available on every machine), so it is not directly comparable to papers that use the official Java METEOR.
- One training run per decoder; no hyperparameter tuning in Milestone 2.

## Files

| Path | Content |
|---|---|
| `comparison.csv`, `comparison.png` | Scores of every model |
| `examples.md` | The same 5 test photos captioned by every model, with one human caption |
| `attention/` | Final model: training curves and history, test scores (greedy, beam 3), best and worst 6 photos (beam 3), attention maps |
| `lstm/` | Plain LSTM: training curves and history, test scores, best photos (the same caption under every photo) |
| `baseline/` | Most-common-caption baseline scores |
| `benchmark/` | BLIP scores and best photos, without and with the prompt |

## Reproduce

```
python -m src.captioning.features --encoder-checkpoint checkpoints/resnet50_pretrained_best/best.pt
python -m src.cli train --task captioning --run-name captioning_attention
python -m src.cli train --task captioning --run-name captioning_lstm --set train.decoder=lstm
python -m src.cli evaluate --task captioning --checkpoint outputs/runs/captioning_attention/best.pt --split test --beam-size 3
python -m src.cli evaluate --task captioning --checkpoint outputs/runs/captioning_attention/best.pt --split test --beam-size 1
python -m src.cli evaluate --task captioning --checkpoint outputs/runs/captioning_lstm/best.pt --split test --beam-size 3
python -m src.cli evaluate --task captioning --checkpoint outputs/runs/captioning_lstm/best.pt --split test --beam-size 1
python -m src.cli evaluate --task captioning --baseline --split test
python -m src.cli evaluate --task captioning --benchmark blip --split test
python -m src.cli evaluate --task captioning --benchmark blip --split test --prompt "this bird has"
```

Training and the BLIP benchmark ran on a Colab T4 GPU (`notebooks/captioning_colab.ipynb`, `notebooks/captioning_benchmark_colab.ipynb`); the evaluations of our models ran on CPU.

## References

- Vinyals et al., 2015. Show and Tell: A Neural Image Caption Generator.
- Xu et al., 2015. Show, Attend and Tell: Neural Image Caption Generation with Visual Attention.
- Li et al., 2022. BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation.
- Reed et al., 2016. Learning Deep Representations of Fine-Grained Visual Descriptions (the CUB captions).
- Papineni et al., 2002 (BLEU); Banerjee and Lavie, 2005 (METEOR); Lin, 2004 (ROUGE); Vedantam et al., 2015 (CIDEr).
