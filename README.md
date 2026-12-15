# From Pixels to Language

## Objectives

This project aims to build an end-to-end multimodal deep learning system that performs three tasks:

- **Image Classification:** Train a CNN encoder from scratch and compare its performance with transfer learning.
- **Image Colorization:** Reconstruct color images from grayscale inputs.
- **Image Captioning:** Generate natural-language descriptions of images using a visual encoder and a sequence decoder.

The same visual encoder serves as the backbone for all three tasks.

## Project Structure

```text
from-pixels-to-language/
├── README.md
├── requirements.txt          # List of required Python libraries and dependencies used in the project
├── configs/                  # Hyperparameters and run settings
├── notebooks/                # Experiments only (not part of the final code)
└── src/
    ├── data/                 # Datasets, transforms, augmentation, caption cleaning and vocabulary
    ├── models/               # Classification CNNs (from scratch and pretrained)
    ├── training/             # Training loops
    ├── evaluation/           # Metrics and benchmarking
    ├── colorization/         # Task 2.1: shared encoder, U-Net decoder, Lab data, training, metrics
    ├── captioning/           # Task 2.2: feature extraction, LSTM decoders, beam search, metrics, BLIP benchmark
    └── cli.py                # Command line interface for every task
tests/                        # Synthetic-data correctness tests (unittest)
results/                      # Saved scores, curves and figures of every task (not source code)
```

## Trained models

All trained checkpoints are in the team Google Drive folder: <https://drive.google.com/drive/folders/1cmIxMpEYPTRVXsbSro2DkyT81G8b0A78>.
Put them under `checkpoints/` with the folder names used on the Drive, for example:

```text
checkpoints/
├── resnet50_pretrained_best/best.pt      # Milestone 1 ResNet-50: the shared encoder of colorization and captioning
├── colorization_stage_b_best/best.pt     # final colorization model
├── captioning_attention/best.pt          # final captioning model (LSTM + attention)
└── captioning_lstm/best.pt               # plain LSTM captioning baseline
```

`checkpoints/` is not committed. The commands below assume these paths.
## Installation

### 1. Create a virtual environment (Optional but recommended)

```bash
python -m venv .venv
```

### 2. Activate the virtual environment

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```cmd
.venv\Scripts\activate.bat
```

### 3. Install dependencies

Install all required Python libraries listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

## Dataset

The project uses the **CUB-200-2011 dataset with captions**, which contains images of 200 bird species, with ten human-written descriptions for each image.

### Loading the Dataset

Install the required library:

```bash
pip install datasets
```

```bash
Load the training and test splits using Hugging Face:

from datasets import load_datasettrain_dataset = load_dataset( "Multimodal-Fatima/CUB_train",split="train")
test_dataset = load_dataset("Multimodal-Fatima/CUB_test",split="test")
print(train_dataset[0])


```
The dataset includes the following fields:
- image: The bird photograph.
- label: The bird species.
- description: Ten captions separated by newline characters.
- file_name: The original image filename.
- id: The record identifier.
For image colorization, grayscale images will be generated from the original color images, which will serve as the target outputs.

## Preprocessed Data for Classification

All preprocessing lives in `src/data/` and runs on the fly while training, so no preprocessed files need to be shared. The dataset downloads automatically from Hugging Face on first use.

| Module | Contents |
|---|---|
| `src/data/transforms.py` | RGB conversion, letterbox resize to 224x224, training augmentation, ImageNet normalization |
| `src/data/splits.py` | Duplicate removal and the stratified train / validation split |
| `src/data/dataset.py` | PyTorch `Dataset` and `get_dataloaders()` |
| `data/splits/train_val_seed42.json` | The saved split (5,091 train / 899 validation); committed so everyone uses the same images |

Load the data in a training script:

```python
from src.data.dataset import get_dataloaders, get_class_names

if __name__ == "__main__":  # required on Windows when num_workers > 0
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=32, num_workers=2)
    class_names = get_class_names()

    for images, labels in train_loader:  # images: (32, 3, 224, 224), labels: (32,) in 0-199
        ...
```

- Training batches are augmented and shuffled; validation and test batches are not.
- Use the validation loader for tuning and model selection; use the test loader only for the final evaluation.
- Check the pipeline: `python -m src.data.dataset`
- Regenerate the split (only if the rules change): `python -m src.data.splits`

## CNN Architectures (Classification Encoder)

Nine architectures from the course lecture *CNN Architectures* are implemented **from scratch** in PyTorch (random initialization, no pretrained weights, no torchvision models):

| Name | Family | Notes |
|---|---|---|
| `alexnet` | AlexNet | Lecture layer table (conv1 64×11×11/4, …, fc 4096-4096) |
| `vgg16`, `vgg19` | VGG | 3×3 convs, 2×2 pools, stages (2,2,3,3,3) / (2,2,4,4,4) |
| `googlenet` | GoogLeNet / Inception v1 | Inception modules, global average pooling, optional auxiliary classifiers |
| `resnet18`, `resnet34` | ResNet | Basic blocks |
| `resnet50`, `resnet101`, `resnet152` | ResNet | Bottleneck blocks |

Architecture details, deviations from the lecture and the data-integration contract are in [src/models/README_cnn_architectures.md](src/models/README_cnn_architectures.md).

### Code layout

```text
src/models/
├── blocks.py        # ConvBlock, InceptionModule, InceptionAux, BasicBlock, Bottleneck, weight init
├── alexnet.py       # AlexNet
├── vgg.py           # Config-driven VGG builder (vgg16, vgg19)
├── googlenet.py     # GoogLeNet + GoogLeNetOutputs
├── resnet.py        # Config-driven ResNet builder (resnet18 … resnet152)
├── factory.py       # create_model(name, num_classes, **kwargs)
└── utils.py         # count_parameters
src/training/
├── config.py        # TrainConfig dataclass (optimizer, LR schedule, early stopping, ...)
├── losses.py        # Loss handling for models with auxiliary outputs
├── train.py         # set_seed, build_optimizer, build_scheduler, train_one_epoch, fit
├── validate.py      # validate (no gradient updates)
├── checkpoint.py    # save_checkpoint / load_checkpoint
└── tracking.py      # MLflowTracker (params, per-epoch metrics, artifacts)
src/evaluation/
├── metrics.py       # accuracy, confusion matrix, per-class and macro precision / recall / F1
├── benchmark.py     # parameter counts, latency, peak memory (CUDA)
└── gradcam.py       # GradCAM, target layers, heatmap overlays and figures, example selection
src/tuning/
├── search_space.py  # grid (Cartesian product) and random (log-uniform, uniform, int, choice) trials
└── study.py         # run_study (resumable), results.json/csv, comparison table
src/tasks/
└── classification.py  # train / tune / evaluate / predict / gradcam: wires data + model + training + tracking
src/cli.py           # command line interface
configs/classification.yaml  # default classification settings
configs/tuning.yaml          # search spaces and trial settings for `tune`
configs/tuning_alexnet.yaml  # the same for AlexNet (pass with --space)
configs/tuning_resnet50_article.yaml  # the same for the pretrained ResNet-50 article run
```

### Command line interface

All training, evaluation and inference runs go through `src/cli.py`. Settings come from [configs/classification.yaml](configs/classification.yaml); shortcut flags and `--set section.key=value` override any value.

```bash
# Train (defaults from the YAML file: resnet18, 60 epochs, SGD + cosine schedule, MLflow on)
python -m src.cli train --task classification --config configs/classification.yaml

# Change the model / hyperparameters from the command line
python -m src.cli train --task classification --model googlenet --epochs 80 --lr 0.05 \
    --set train.model_kwargs.batch_norm=true --set train.model_kwargs.aux_logits=false

# Evaluate the best checkpoint on the held-out test split (see "Evaluation metrics" below)
python -m src.cli evaluate --task classification --checkpoint outputs/runs/<run_name>/best.pt --split test

# Predict the species of one or more images (top-5)
python -m src.cli predict --task classification --checkpoint outputs/runs/<run_name>/best.pt --image bird.jpg
```

Useful flags for `train`: `--model`, `--epochs`, `--lr`, `--batch-size`, `--optimizer`, `--scheduler`, `--seed`, `--run-name`, `--output-dir`, `--experiment`, `--tracking-dir`, `--tracking-uri`, `--no-tracking`, `--set`. Run `python -m src.cli train --help` for the full list.

Each run is saved to `outputs/runs/<run_name>/` (`best.pt`, `last.pt`, `history.json`). Checkpoints also store the class names and input size, so `predict` works without downloading the dataset.

### Evaluation metrics

`evaluate` reports accuracy, precision, recall, F1-score and the confusion matrix, and saves them next to the checkpoint:

| File | Contents |
|---|---|
| `<split>_metrics.json` | `loss`, `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, `images`, `epoch` |
| `<split>_per_class_metrics.csv` | `precision`, `recall`, `f1` and `support` (number of images) of each species |
| `<split>_confusion_matrix.csv` | Image counts per species pair; rows are the actual species, columns the predicted one |
| `<split>_confusion_matrix.png` | Heatmap of the matrix; each row is a share of that species' images, on a square-root color scale |

Precision, recall and F1 are macro averages: each species counts equally, whatever its number of images. A value that would divide by zero (for example the precision of a species that is never predicted) counts as 0. Results match scikit-learn's `average="macro", zero_division=0`.

### Experiment tracking (MLflow)

With `tracking.enabled: true` (the default), every training run is logged to MLflow: all hyperparameters, parameter counts, per-epoch `train_loss`, `train_accuracy`, `val_loss`, `val_accuracy` and `lr` (shown as curves), the best epoch, `history.json`, and the checkpoint path. Set `tracking.log_checkpoints: true` to upload the `.pt` files too (VGG checkpoints exceed 1 GB).

Runs are stored in one tracking folder (`tracking.dir`, default `outputs/mlflow/`) holding an SQLite database `mlflow.db` and an `artifacts/` folder. (Recent MLflow versions no longer accept the old `./mlruns` folder backend.) Open the MLflow UI with:

```bash
mlflow ui --backend-store-uri sqlite:///outputs/mlflow/mlflow.db   # then open http://127.0.0.1:5000
```

On Colab, keep both the run folders and the tracking folder on Google Drive so they survive the session:

```bash
python -m src.cli train --task classification \
    --output-dir /content/drive/MyDrive/from-pixels-to-language/runs \
    --tracking-dir /content/drive/MyDrive/from-pixels-to-language/mlflow
```

To browse those runs on your PC, download the Drive `mlflow` folder and run `mlflow ui --backend-store-uri sqlite:///<path>/mlflow/mlflow.db`. Artifact links point to the Drive paths; the metrics and parameters are all inside `mlflow.db`.

### Hyperparameter tuning (grid and random search)

`python -m src.cli tune` trains one short run ("trial") per hyperparameter setting and compares them on the **validation** split (`train.monitor`, default `val_accuracy`); the test split is never used for tuning. The search space and trial settings are in [configs/tuning.yaml](configs/tuning.yaml); the base settings still come from `configs/classification.yaml`.

| | Grid search | Random search |
|---|---|---|
| Values | `learning_rate` {0.02, 0.05, 0.1}, `weight_decay` {5e-4, 2e-3}, `label_smoothing` {0, 0.1, 0.2} | `learning_rate` log-uniform [0.003, 0.1], `weight_decay` log-uniform [1e-4, 5e-3], `label_smoothing` ∈ {0, 0.1, 0.2} |
| Trials | 6: fractional grid; `learning_rate` × `weight_decay` fully crossed, `label_smoothing` rotated so each value is used twice (`grid_crossed` in the YAML; the full product would be 18) | 6 (sampled with `random.seed: 0`) |

Every trial records its `learning_rate`, `weight_decay` and `label_smoothing` in `results.json` (`hyperparameters`) and `results.csv`.

The random `learning_rate` range was extended below the grid's lowest value (0.02), because the grid's best trial used 0.02 and accuracy fell as the learning rate rose. It still contains the whole grid range, so both searches can be compared.

Every trial uses the same model (ResNet-18), data, training seed and length (12 epochs, 1 warm-up epoch, cosine schedule, no early stopping); only the tuned values differ.

```bash
python -m src.cli tune --task classification --method grid
python -m src.cli tune --task classification --method random
python -m src.cli compare-tuning outputs/runs/tune_resnet18_grid outputs/runs/tune_resnet18_random \
    --output outputs/tuning_comparison.md
```

Each study is saved to `<output.dir>/tune_<model>_<method>/`: one folder per trial (`trial_00/` …, with `best.pt`, `history.json`, `trial_result.json`) plus `results.json` and `results.csv`. **Re-running the same command resumes the study**: finished trials are skipped and an interrupted trial restarts from scratch, which helps when a Colab session disconnects. Use `--study-name` for a new study with a different search space.

At the end, `tune` prints the `train` command for a full-length run with the best setting. `compare-tuning` prints a table with each study's best validation accuracy, best parameters, number of trials and total/per-trial time.

In MLflow (experiment `tuning`), each study is a parent run (search space, best trial and parameters, `best_val_accuracy`, `total_minutes`, per-trial `trial_val_accuracy`) and each trial is a nested child run with the usual per-epoch curves.

Useful flags: `--num-trials` and `--search-seed` (random search), `--space` (another YAML file), `--epochs` (trial length), plus every `train` flag (`--model`, `--output-dir`, `--tracking-dir`, `--set`, ...).

On Colab (one T4 epoch of ResNet-18 takes about 63 s, so each study takes about 6 × 12 × 63 s ≈ 75 min):

```bash
python -m src.cli tune --task classification --method grid \
    --output-dir /content/drive/MyDrive/from-pixels-to-language/runs \
    --tracking-dir /content/drive/MyDrive/from-pixels-to-language/mlflow
# same with --method random, then compare-tuning on the two Drive study folders
```

#### AlexNet

[configs/tuning_alexnet.yaml](configs/tuning_alexnet.yaml) is the same search for the from-scratch AlexNet; pass it with `--space` (it also selects the model).

| | Grid search | Random search |
|---|---|---|
| Values | `learning_rate` {0.003, 0.01, 0.03}, `weight_decay` {5e-4, 2e-3}, `label_smoothing` {0, 0.1, 0.2} | `learning_rate` log-uniform [0.002, 0.04], `weight_decay` log-uniform [1e-4, 5e-3], `label_smoothing` ∈ {0, 0.1, 0.2} |
| Trials | 6 (fractional grid; includes the baseline's setting) | 6 (sampled with `random.seed: 0`) |

Each trial runs 30 epochs with 3 warm-up epochs, because the AlexNet baseline had only 5.9% validation accuracy at epoch 12 and its train/validation gap only opens from about epoch 20. The learning rates are lower than ResNet-18's because AlexNet has no batch norm. At the baseline's roughly 72 s per epoch, a study takes up to about 3.6 hours (6 × 30 × 72 s); it can be resumed if Colab disconnects.

```bash
python -m src.cli tune --task classification --method grid --space configs/tuning_alexnet.yaml \
    --output-dir /content/drive/MyDrive/from-pixels-to-language/runs \
    --tracking-dir /content/drive/MyDrive/from-pixels-to-language/mlflow
# same with --method random, then compare-tuning on tune_alexnet_grid and tune_alexnet_random
```

#### ResNet-50 (pretrained, article approach)

[configs/tuning_resnet50_article.yaml](configs/tuning_resnet50_article.yaml) searches around the `resnet50_article` run (80.2% validation, 80.9% test before tuning). It names `configs/classification_article.yaml` as its base config, so Adam, 375 px images, the random crop and batch size 24 apply without `--config`.

| | Grid search | Random search |
|---|---|---|
| Values | `learning_rate` {5e-5, 1e-4, 2e-4}, `weight_decay` {0, 1e-4}, `label_smoothing` {0, 0.1, 0.2} | `learning_rate` log-uniform [3e-5, 3e-4], `weight_decay` ∈ {0, 1e-5, 1e-4, 1e-3}, `label_smoothing` ∈ {0, 0.1, 0.2} |
| Trials | 6 (fractional grid; includes the untuned setting) | 6 (sampled with `random.seed: 0`) |

Each trial runs 15 epochs: the untuned run had already reached 78.1% validation accuracy by then. At its roughly 195 s per epoch on a T4, a study takes about 4.9 hours (6 × 15 × 195 s); it can be resumed if Colab disconnects.

```bash
python -m src.cli tune --task classification --method grid --space configs/tuning_resnet50_article.yaml \
    --output-dir /content/drive/MyDrive/from-pixels-to-language/runs \
    --tracking-dir /content/drive/MyDrive/from-pixels-to-language/mlflow
# same with --method random, then compare-tuning on tune_resnet50_article_grid and tune_resnet50_article_random
```

### Transfer learning (pretrained ResNet-18 and ResNet-50)

Two torchvision models with ImageNet weights (`IMAGENET1K_V1`, the original release most published CUB results use). In both, the last layer (1000 ImageNet classes) is replaced with a new layer for the 200 species. Our own ResNets cannot load the ImageNet weights because their layers are named differently. Code: [src/models/pretrained.py](src/models/pretrained.py).

| Model | Compared with | What the comparison shows |
|---|---|---|
| `resnet18_pretrained` | from-scratch `resnet18` (same architecture, same 11.3M parameters) | the effect of pretraining alone |
| `resnet50_pretrained` | `resnet18_pretrained` (both pretrained) and published CUB results | the effect of a bigger model; benchmarking |
| `vgg16_pretrained` | from-scratch `vgg16` (same architecture, 134M parameters) | the effect of pretraining on VGG (fine-tune with `--set train.learning_rate=0.001`) |
| `alexnet_pretrained` | from-scratch `alexnet` (same 57.8M parameters) | the effect of pretraining on AlexNet (fine-tune with `--set train.learning_rate=0.001`) |
| `resnet50_article` | `resnet50_pretrained` (same network unless `--set train.model_kwargs.use_attention=true`) | the article approach ("Bird by Bird using Deep Learning"), with optional attention blocks |

```bash
# Fine-tune every layer (20 epochs, lr 0.01, weight decay 1e-4; see the YAML for why)
python -m src.cli train --task classification --config configs/classification_pretrained.yaml
python -m src.cli train --task classification --config configs/classification_pretrained.yaml \
    --model resnet18_pretrained --run-name resnet18_pretrained

# Optional: train only the new last layer (feature extraction), for comparison
python -m src.cli train --task classification --config configs/classification_pretrained.yaml \
    --set train.model_kwargs.freeze_backbone=true --run-name resnet50_frozen

# Test evaluation, same as for any checkpoint
python -m src.cli evaluate --task classification --checkpoint outputs/runs/<run_name>/best.pt
```

It uses the same data, preprocessing and seed as the from-scratch runs; the images are already normalized with the ImageNet mean and std that the weights expect. The weights (~45 MB for ResNet-18, ~100 MB for ResNet-50) are downloaded once to `~/.cache/torch` the first time the model is built.

### Grad-CAM (what the model looks at)

Grad-CAM shows which image regions support a class score. It works with every from-scratch and pretrained model, and needs only a checkpoint from `train`:

```bash
# 5 correctly and 5 incorrectly classified test images
python -m src.cli gradcam --task classification --checkpoint outputs/runs/<run_name>/best.pt

# More images, the validation split, or heatmaps of the true species instead of the predicted one
python -m src.cli gradcam --task classification --checkpoint outputs/runs/<run_name>/best.pt \
    --num-examples 10 --split val --target-class actual
```

Figures are saved to `outputs/GradCAM/correct/` and `outputs/GradCAM/incorrect/` as `<model>_<split>_<image index>.png`, so several models can share the folders. Each figure shows the original image, the heatmap and the overlay, with the actual label, predicted label and prediction confidence. The original image is the model's input: letterboxed, so the gray bars are padding.

The images are picked in a seeded random order (`--seed`), because the splits are sorted by species. Each folder prefers different species. If there are not enough examples, a warning says how many were found.

| Model | Target layer | Feature map at 224 input |
|---|---|---|
| `alexnet`, `alexnet_pretrained` | `features[-2]`: last conv + ReLU, before the last max pool | 13×13 |
| `vgg16`, `vgg19`, `vgg16_pretrained` | `features[-2]`: last conv + ReLU, before the last max pool | 14×14 |
| `googlenet` | `inception5b` | 7×7 |
| `resnet18` … `resnet152`, `resnet18_pretrained`, `resnet50_pretrained` | `layer4[-1]`: last residual block | 7×7 |

From Python, with any batch of preprocessed images and either the predicted classes or classes of your choice:

```python
from src.evaluation.gradcam import GradCAM, overlay_heatmap

cam = GradCAM(model)                         # or GradCAM(model, target_layer=model.layer3[-1])
result = cam(images)                         # explains each image's predicted class
result = cam(images, target_classes=labels)  # explains the given classes
result.heatmaps                              # [N, H, W] in 0-1; also target_classes, predictions, confidences
```

Each heatmap is scaled to its own peak, so colors show where the evidence is within one image; they cannot be compared between images. A heatmap can be all zero if no region has positive evidence for the class.

### Creating a model

```python
import torch
from src.models import available_models, create_model, count_parameters

print(available_models())
# ['alexnet', 'vgg16', 'vgg19', 'googlenet', 'resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152']

model = create_model("resnet18", num_classes=200)
logits = model(torch.randn(8, 3, 224, 224))      # [8, 200], raw logits (no softmax)
features = model.forward_features(torch.randn(8, 3, 224, 224))  # last conv feature map
total, trainable = count_parameters(model)
```

Common options (passed as keyword arguments to `create_model`):

| Option | Models | Default | Meaning |
|---|---|---|---|
| `in_channels` | all | `3` | Use `1` for grayscale input |
| `dropout` | AlexNet, VGG, GoogLeNet | 0.5 / 0.5 / 0.4 | Classifier dropout |
| `batch_norm` | VGG, GoogLeNet | `False` | Add BatchNorm after every conv (not in the original networks) |
| `aux_logits` | GoogLeNet | `True` | Build the two auxiliary classifiers |

Model names are case-insensitive; `inception_v1` is an alias for `googlenet`. Unknown names or an invalid `num_classes` raise `ValueError`.

**GoogLeNet output exception:** with `aux_logits=True` and `model.train()`, GoogLeNet returns `GoogLeNetOutputs(logits, aux1, aux2)`; in eval mode (or with `aux_logits=False`) it returns plain logits like every other model. The training utilities handle both automatically.

### Running the correctness tests

The tests use random tensors only (no dataset needed) and the standard-library `unittest`:

```bash
python -m unittest -v                                   # everything
python -m unittest tests.test_shapes -v                 # one file
```

Environment variables narrow the run on slower machines:

```powershell
# PowerShell
$env:TEST_MODELS = "alexnet,resnet18"; python -m unittest -v
```

```bash
# bash
TEST_MODELS=alexnet,resnet18 TEST_IMAGE_SIZE=160 python -m unittest -v
```

Supported variables: `TEST_MODELS`, `TEST_BATCH_SIZE` (default 2), `TEST_NUM_CLASSES` (default 10), `TEST_IMAGE_SIZE` (default 224). These values are for technical testing only and do not reflect the real dataset.

> VGG-16/19 have ~140M parameters; a backward pass needs more than 1 GB of free RAM. The per-model backward test runs each model in its own subprocess so memory is released between models.

### Running the technical benchmark

```bash
python -m src.evaluation.benchmark                                  # all models, CPU or GPU (auto)
python -m src.evaluation.benchmark --models resnet18 vgg16 --batch-size 8 --device cuda
```

Results are written to `results/benchmark_<device>.json` (with the hardware/software environment) and `.csv`. The benchmark measures parameter counts and eval-mode forward latency (with warm-up and CUDA synchronization); peak memory is reported on CUDA only. `--num-classes` defaults to 1000 so parameter counts are comparable with the lecture's ImageNet figures. These are cost measurements, **not** accuracy results.

### Training from Python (without the CLI)

The training code does not load or preprocess data. It accepts any iterable (normally a `torch.utils.data.DataLoader`) yielding `(images, labels)` with `images` as a float tensor `[N, C, H, W]` and `labels` as a long tensor `[N]` of class indices.

```python
from src.models import create_model
from src.training import TrainConfig, fit, set_seed

config = TrainConfig(model_name="resnet18", num_classes=200, epochs=30,
                     optimizer="sgd", learning_rate=0.01, batch_size=32, seed=42)
set_seed(config.seed)                                  # reproducible weight initialization
model = create_model(config.model_name, num_classes=config.num_classes, **config.model_kwargs)

result = fit(model, train_loader, val_loader, config, run_dir="outputs/runs/resnet18",
             on_epoch_end=lambda epoch, metrics: print(epoch, metrics))
```

`fit` writes `last.pt`, `best.pt` (selected by `config.monitor`: `val_accuracy` or `val_loss`) and `history.json` (config plus per-epoch metrics) into `run_dir`. The `on_epoch_end` hook is where `MLflowTracker.log_epoch` plugs in. Lower-level pieces (`train_one_epoch`, `validate`, `save_checkpoint`, `load_checkpoint`, `build_optimizer`, `build_scheduler`) can be used directly.

Training options in `TrainConfig` (and the `train:` section of the YAML file):

| Option | Values | Meaning |
|---|---|---|
| `optimizer` | `sgd`, `adam`, `adamw` | With `learning_rate`, `momentum` (SGD), `weight_decay` |
| `scheduler` | `none`, `cosine`, `step`, `plateau` | Per-epoch LR schedule; `min_lr` (cosine), `step_size`/`gamma` (step), `plateau_patience`/`gamma` (plateau) |
| `warmup_epochs` | int | Linear LR warm-up before the schedule (not with `plateau`) |
| `label_smoothing` | 0 – <1 | Applied to the training loss only; validation loss stays plain cross-entropy |
| `early_stopping_patience` | int or `null` | Stop after this many epochs without improvement in `monitor` |
| `aux_weight` | float | Weight of GoogLeNet's auxiliary losses (default 0.3) |

### Known limitations

- No accuracy results reported yet; only a 3-epoch sanity run (ResNet-18, ~2% val accuracy) has been done on Colab.
- No mixed precision; no resuming from `last.pt`.
- Peak memory is only measured on CUDA.
- Training VGG and GoogLeNet without BatchNorm from scratch on ~6k images may be unstable; `batch_norm=True` is available as a documented deviation.

## Colorization (Task 2.1)

A grayscale photo goes in, a color photo comes out. Photos are converted to the Lab color space: the model gets the lightness channel **L** and predicts the two color channels **ab**. The encoder is the Milestone 1 ResNet-50 classifier (`resnet50_pretrained`) without its last layer. A U-Net decoder upsamples its features back to 224 × 224, with skip connections from every encoder stage. The grayscale/color pairs are built on the fly from the CUB photos; the 9 photos that are already grayscale are left out (their target would be "no color").

| Module | Contents |
|---|---|
| `src/colorization/color.py` | RGB ↔ Lab conversion |
| `src/colorization/dataset.py` | Lab pairs on the same train / validation / test split as classification |
| `src/colorization/encoder.py` | Shared ResNet encoder: every stage's feature map, `freeze()` / `unfreeze(stages)` |
| `src/colorization/decoder.py` | U-Net decoder (skip connections can be switched off for an ablation) |
| `src/colorization/train.py`, `task.py` | Training loop, evaluation, gray baseline, prediction |
| `src/colorization/metrics.py` | PSNR and MAE |
| `configs/colorization.yaml` | Default settings (Option A: encoder frozen) |

### Commands

```bash
# Gray baseline (no model, ab = 0): the score to beat
python -m src.cli evaluate --task colorization --baseline --split test

# Option A: encoder frozen, only the decoder is trained (up to 20 epochs, early stopping)
python -m src.cli train --task colorization --run-name colorization_option_a \
    --set train.encoder_checkpoint=checkpoints/resnet50_pretrained_best/best.pt

# Stage B: continue from Option A with layer3 + layer4 of the encoder unfrozen (10 epochs)
python -m src.cli train --task colorization --run-name colorization_stage_b \
    --set train.init_checkpoint=outputs/runs/colorization_option_a/best.pt \
    --set "train.trainable_stages=[layer3, layer4]" --set train.learning_rate=0.0001 --epochs 10

# Control for Stage B: the same 10 extra epochs with the encoder still frozen
python -m src.cli train --task colorization --run-name colorization_option_a_plus10 \
    --set train.init_checkpoint=outputs/runs/colorization_option_a/best.pt \
    --set train.learning_rate=0.0001 --epochs 10

# Test scores (PSNR, MAE) and an example figure
python -m src.cli evaluate --task colorization --checkpoint checkpoints/colorization_stage_b_best/best.pt --split test

# Benchmark: the open-source colorizer of Zhang et al. (ECCV 2016), same test photos and metrics
python -m src.cli evaluate --task colorization --benchmark eccv16 --split test

# Colorize your own photos (color photos are converted to gray first) -> outputs/colorization/predictions/
python -m src.cli predict --task colorization --checkpoint checkpoints/colorization_stage_b_best/best.pt --image bird.jpg
```

Training was run on a Colab / Kaggle T4 GPU (`notebooks/colorization_option_a.ipynb`, `notebooks/colorization_stage_b_colab.ipynb`). Runs are logged to MLflow (experiment `colorization`).

### Results (test split, 5,790 photos)

| Model | PSNR (dB, higher is better) | MAE (lower is better) |
|---|---|---|
| Gray baseline (no color) | 22.62 | 0.0586 |
| Option A: encoder frozen | 24.18 | 0.0460 |
| Control: Option A + 10 epochs, encoder frozen | 24.18 | 0.0459 |
| **Stage B: layer3 + layer4 fine-tuned (final)** | **24.28** | **0.0458** |
| Zhang et al. 2016, released weights (benchmark) | 21.99 | 0.0581 |

Scores, training curves and example figures are in `results/colorization/`.

## Captioning (Task 2.2)

The encoder is frozen, so every photo is run through it **once** and its last feature map is saved: a 7 × 7 grid of 49 regions with 2,048 numbers each. A decoder then writes the caption one word at a time, each word chosen from the image features and the words written so far.

Two decoders are compared:

- **Plain LSTM (Show and Tell):** sees the average of the 49 regions once, as its starting memory.
- **LSTM with attention (Show, Attend and Tell), final model:** before every word it computes a weighted average of the 49 regions, so each word can look at a different part of the bird.

Captions are cleaned and turned into word ids by `src/data/captions.py` (1,112-word vocabulary, at most 30 words). The model trains on (photo, caption) pairs with teacher forcing: it always gets the true previous word as input. At inference it feeds back its own words, with greedy decoding or beam search.

| Module | Contents |
|---|---|
| `src/captioning/features.py` | Runs the frozen encoder once and saves the 49 region features of every photo |
| `src/captioning/dataset.py` | Features paired with captions; all human captions of a photo as references |
| `src/captioning/decoder.py` | Plain LSTM and attention LSTM decoders |
| `src/captioning/train.py`, `task.py` | Training loop, evaluation, most-common-caption baseline, prediction |
| `src/captioning/generate.py` | Greedy decoding and beam search |
| `src/captioning/metrics.py` | BLEU-1 to 4, METEOR, ROUGE-L, CIDEr |
| `src/captioning/benchmark.py` | Open-source BLIP captioner, scored with the same references and metrics |
| `src/captioning/visualize.py` | Generated vs. human captions; per-word attention maps |
| `configs/captioning.yaml` | Default settings (attention decoder) |

### Commands

```bash
# 1. Extract the encoder features once (about 2.3 GB in outputs/captioning/features/)
python -m src.captioning.features --encoder-checkpoint checkpoints/resnet50_pretrained_best/best.pt

# 2. Train the two decoders
python -m src.cli train --task captioning --run-name captioning_attention
python -m src.cli train --task captioning --run-name captioning_lstm --set train.decoder=lstm

# 3. Test scores: beam search with 3 beams, and greedy decoding (--beam-size 1)
python -m src.cli evaluate --task captioning --checkpoint outputs/runs/captioning_attention/best.pt --split test --beam-size 3
python -m src.cli evaluate --task captioning --checkpoint outputs/runs/captioning_attention/best.pt --split test --beam-size 1
python -m src.cli evaluate --task captioning --checkpoint outputs/runs/captioning_lstm/best.pt --split test --beam-size 3

# 4. Baseline (the most common training caption for every photo) and the BLIP benchmark
python -m src.cli evaluate --task captioning --baseline --split test
python -m src.cli evaluate --task captioning --benchmark blip --split test
python -m src.cli evaluate --task captioning --benchmark blip --split test --prompt "this bird has"

# 5. Caption your own photos; also saves an attention map per photo -> outputs/captioning/predictions/
python -m src.cli predict --task captioning --checkpoint checkpoints/captioning_attention/best.pt --image bird.jpg \
    --encoder-checkpoint checkpoints/resnet50_pretrained_best/best.pt
```

Training and the BLIP benchmark were run on a Colab T4 GPU (`notebooks/captioning_colab.ipynb`, `notebooks/captioning_benchmark_colab.ipynb`); the evaluations of our models run on CPU. Runs are logged to MLflow (experiment `captioning`).

### Results (test split, 5,794 photos)

| Model | Decoding | BLEU-4 | METEOR | ROUGE-L | CIDEr | Different captions |
|---|---|---|---|---|---|---|
| Most common training caption (baseline) | - | 0.576 | 0.691 | 0.706 | 0.405 | 1 |
| Plain LSTM | beam 3 | 0.576 | 0.691 | 0.706 | 0.405 | 1 |
| LSTM + attention | greedy | 0.500 | 0.609 | 0.622 | 0.460 | 1,365 |
| **LSTM + attention (final)** | **beam 3** | **0.675** | **0.744** | **0.753** | **0.834** | 214 |
| BLIP base, zero-shot (benchmark) | beam 3 | 0.074 | 0.218 | 0.322 | 0.034 | 1,449 |
| BLIP base, prompt "this bird has" (benchmark) | beam 3 | 0.196 | 0.369 | 0.476 | 0.163 | 615 |

The full analysis, the attention maps and example captions are in [results/captioning/README.md](results/captioning/README.md).

## Running the Milestone 2 tests

The colorization and captioning tests use random data only (no dataset or checkpoint needed):

```bash
python -m unittest discover -s src/colorization/tests -t . -v
python -m unittest discover -s src/captioning/tests -t . -v
```

**References**
- CUB-200-2011 Official Dataset Website
- CUB Training Dataset — Hugging Face
- CUB Test Dataset — Hugging Face
