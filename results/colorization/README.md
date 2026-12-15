# Colorization results (Task 2.1)

Our final colorization model is the **U-Net decoder on the Milestone 1 ResNet-50 encoder (`resnet50_pretrained`), with the encoder's last two stages (layer3, layer4) fine-tuned (Stage B)**. On the 5,790 test photos it reaches **PSNR 24.28 dB and MAE 0.0458**, against 22.62 dB and 0.0586 for the gray input itself. The model gets backgrounds (leaves, water, sky) mostly right but paints birds in pale, safe colors and misses small bright patches such as yellow throats. Fine-tuning the encoder (Stage B) adds only 0.10 dB over training the decoder alone with the encoder frozen, within what one run can show. The open-source colorizer of Zhang et al. (2016), run on the same photos without training on CUB, scores PSNR 21.99 dB: its colors are more vivid but often wrong, which these metrics punish.

## Task and data

The model sees a grayscale photo and predicts its colors. Every CUB photo is converted to the Lab color space: **L** (lightness, 0-100) is the grayscale input, **a** and **b** (green-red and blue-yellow, about -110 to 110) are the targets. Predicting only ab means the output always has exactly the brightness of the input. Pairs are built on the fly (`src/colorization/dataset.py`), on the same train / validation / test split as classification, minus the 9 photos that are already grayscale (their target would be "no color").

| Split | Photos | Images seen by the model |
|---|---|---|
| Training | 5,086 | random crop (60-100% of the photo) to 224 x 224, horizontal flip; no color jitter (it would change the targets) |
| Validation | 899 | short side resized to 224, center crop |
| Test | 5,790 | same as validation |

## Model

```
gray photo (L as 3 equal channels, ImageNet-normalized)
  -> ResNet-50 encoder (Milestone 1 classifier without its last layer)
       stem 64 x 112²  layer1 256 x 56²  layer2 512 x 28²  layer3 1024 x 14²  layer4 2048 x 7²
  -> 1x1 conv 2048 -> 512 (bottleneck)
  -> U-Net decoder: 4 upsampling steps (256, 128, 64, 32 channels), each joined with the encoder
     feature map of the same size (skip connections), then a last upsampling to 224 x 224
  -> 2 channels, tanh -> ab / 110 in [-1, 1]
output photo = Lab(input L, predicted ab) -> RGB
```

| Part | Parameters |
|---|---|
| Encoder (ResNet-50 without its last layer) | 23.5M, of which layer3 + layer4 hold 22.1M |
| Decoder | 6.5M |

The skip connections carry the fine edges of the early stages to the output, so colors stay aligned with the bird's outline; the deep stages tell the decoder what is in the photo (bird, leaves, water). Loss: L1 on ab / 110, which is less sensitive than L2 to the many photos where several colors are plausible.

## Experiments

Three runs, each one changing one thing. Settings are in `configs/colorization.yaml`; each run's settings and per-epoch scores are in its `history.json`.

| Run | Encoder | Starts from | Epochs | Learning rate | Best epoch | Validation L1 | Validation PSNR |
|---|---|---|---|---|---|---|---|
| Option A | frozen | random decoder | 20 | 5e-4, cosine, 1 warm-up epoch | 17 | 0.0774 | 24.32 dB |
| Stage B | layer3 + layer4 trained, at 1/10 of the decoder's rate | Option A | 10 | 1e-4, cosine | 5 | 0.0775 | 24.42 dB |
| Control | frozen | Option A | 10 | 1e-4, cosine | 9 | 0.0780 | 24.30 dB |

All runs: AdamW (weight decay 1e-4), batch 32, mixed precision, early stopping on validation L1 (patience 5), seed 42; a Kaggle / Colab T4 GPU (about 33 s per epoch for Option A, 60-70 s for Stage B and the control on a different machine).

**Why the control.** Stage B trains for 10 more epochs than Option A. The control trains the same 10 extra epochs with the same learning rate but keeps the encoder frozen, so the difference between Stage B and the control is the effect of fine-tuning alone, not of training longer.

## Results

Test split, 5,790 photos. Every score is computed on the RGB image rebuilt from the same L, so it measures only the colors.

| Model | PSNR (dB) | MAE | MAE in 8-bit levels |
|---|---|---|---|
| Gray baseline: the input itself (ab = 0) | 22.62 | 0.0586 | 14.9 / 255 |
| Option A: encoder frozen | 24.18 | 0.0460 | 11.7 / 255 |
| Control: Option A + 10 epochs, encoder frozen | 24.18 | 0.0459 | 11.7 / 255 |
| **Stage B: layer3 + layer4 fine-tuned (final)** | **24.28** | **0.0458** | **11.7 / 255** |
| Zhang et al. 2016, released weights (benchmark) | 21.99 | 0.0581 | 14.8 / 255 |

**Metrics.** MAE is the mean absolute difference between predicted and true RGB values (0 to 1; 0 is perfect). PSNR is 10 · log10(1 / MSE) in dB per photo, averaged over photos (higher is better); +3 dB means the squared error halved. Because L is always exact, a photo with no color at all already scores 22.62 dB, so a model is judged by how far it beats that baseline. Stage B's +1.66 dB means about 32% less squared color error than the gray input.

## What the results show

**The model learns the scene, not the bird.** In `stage_b/test_examples.png`, leaves are green, water grey-blue and sky pale blue, close to the truth. The birds are paler than they really are: the yellow throats of #2484 and #5793 come out grey or faint yellow, and the brown body of #828 comes out grey. A gray photo often does not determine a bird's color (many species have the same lightness pattern in different colors). A loss on the color values is then smallest for a compromise between the possible colors. L1 picks their median, which is less gray than the mean that L2 would pick, but still muted, so the model plays safe. Backgrounds are easier because leaves are almost always green and water almost always grey-blue.

**Fine-tuning the encoder barely helps.** Stage B beats the control by 0.10 dB on the test split, and on validation its best L1 (0.0775) is no better than Option A's (0.0774). Training loss keeps falling in all three runs (Option A: 0.094 to 0.067) while validation L1 stops improving after about 10 epochs: the decoder starts to memorize the training photos. With 22.1M more trainable parameters, Stage B overfits faster (best epoch 5 of 10). The frozen classification features are already about as useful as the 5,086 training photos allow. We chose Stage B as final because it has the best validation PSNR (24.42 dB) and test scores, but the three models are practically equal; one run per setting cannot separate 0.1 dB.

**PSNR rewards caution.** A model that paints a red bird red when it is really blue loses more PSNR than one that paints it grey. Our scores therefore favour the muted outputs we see; a more vivid model can look better to a person and still score lower (see the benchmark).

## Benchmark against Zhang et al. (2016)

We run an open-source model ourselves on our data (brief, Section 5.11): **Colorful Image Colorization** (Zhang, Isola and Efros, ECCV 2016), with the authors' released weights (`src/colorization/benchmark.py`, notebook `notebooks/colorization_benchmark_colab.ipynb`). It is a VGG-style network trained on 1.3 million ImageNet photos, not on CUB.

**What matches.** The same 5,790 test photos, the same center crop to 224 x 224, the same L channel as input, and the same metric code (`metrics.image_scores`); its example figure shows the same 8 photos as ours.

**What differs.** The network expects 256 x 256 inputs, so L is resized to 256 for it and its colors resized back to 224. It is trained on a different dataset. It also has a different goal: it predicts a probability for each of 313 color bins and was designed to produce vivid, plausible colors rather than the average color, which PSNR and MAE penalize when the guess is wrong.

**Result.** Zhang et al. score **PSNR 21.99 dB and MAE 0.0581** on the 5,790 test photos (97 s on a Colab T4), against 24.28 dB and 0.0458 for our final model. Their PSNR is even 0.63 dB below the gray input (22.62 dB); their MAE is about equal to it (0.0581 against 0.0586).

**Why it scores lower.** `benchmark/test_eccv16_examples.png` shows the same 8 photos as our figure. Its colors are much more vivid than ours, and often right for the scene: green grass and leaves, blue water and sky. But many are wrong for the bird: the grey gull (#1655) turns pink, the grey albatross (#0) brown with an orange wingtip, the yellow throat of #5793 orange, and orange smudges appear in empty corners (#1655, #2484). A vivid wrong color is farther from the truth than gray, so PSNR, which squares the errors, drops below the gray baseline. MAE, which does not square them, ends up about equal to gray. Our model plays safe (muted colors), which these metrics reward. To a person, some of Zhang's photos look more colorful and lifelike than ours even where they are wrong: the scores measure closeness to the true colors, not realism.

**Fairness.** Zhang's network was trained for vivid results on ImageNet, not on CUB, and it never saw these bird species with their true colors. Ours was trained on CUB photos with an L1 loss that directly lowers the error these metrics measure. The comparison shows that our model is better at matching the true colors of CUB birds. It does not show that our model is the better colorizer in general.

## Limitations

- Birds come out in muted colors; small bright patches (throats, crowns, legs) are mostly lost.
- One run per setting, so differences of about 0.1 dB between Option A, the control and Stage B are not meaningful.
- Training loss keeps falling while validation stalls: more data, stronger augmentation or a smaller decoder could help; we did not try them.
- No skip-connection ablation was run, although the code supports it (`--set train.skip_connections=false`).
- PSNR and MAE only measure closeness to the true colors, not how natural a photo looks; we have no perceptual metric or human rating.
- The encoder is the earlier ResNet-50 classifier (74.5% test accuracy), not the final one (80.9%), so that colorization and captioning share the same encoder (see the report).

## Files

| Path | Content |
|---|---|
| `gray_baseline/` | Test scores and example figure of the gray input |
| `option_a/` | Encoder frozen: history, training curves, test scores, example figure |
| `stage_b/` | Final model: history, training curves, test scores, example figure |
| `control/` | Option A + 10 epochs, encoder frozen: history, curves, test scores, example figure |
| `benchmark/` | Zhang et al. 2016 test scores and example figure |
| `dataset_preview.png` | Grayscale inputs and their color targets |

## Reproduce

The exact commands are in the main [README](../../README.md#colorization-task-21). Training ran on Colab and Kaggle (`notebooks/colorization_option_a.ipynb`, `notebooks/colorization_stage_b_colab.ipynb`).

## References

- Zhang, R., Isola, P., Efros, A. A. Colorful Image Colorization. ECCV 2016; code and weights: <https://github.com/richzhang/colorization>.
- Ronneberger, O., Fischer, P., Brox, T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015.
- He, K., Zhang, X., Ren, S., Sun, J. Deep Residual Learning for Image Recognition. CVPR 2016.
