"""Shared visual encoder for Milestone 2 (colorization and captioning).

The encoder is the convolutional body of a Milestone 1 classifier: the ResNet without its
global average pool and last layer. It returns the feature map of every stage, because

    * colorization (U-Net decoder) needs all of them as skip connections, and
    * captioning needs only the last one (``features[-1]``).

Feature maps of a torchvision ResNet-50 at a 224 x 224 input:

    stage    module                     shape            scale
    stem     conv1 + bn1 + relu         [N,   64, 112, 112]   1/2
    layer1   maxpool + layer1           [N,  256,  56,  56]   1/4
    layer2   layer2                     [N,  512,  28,  28]   1/8
    layer3   layer3                     [N, 1024,  14,  14]   1/16
    layer4   layer4                     [N, 2048,   7,   7]   1/32

Freezing: ``requires_grad = False`` stops the weights from changing, but BatchNorm still
updates its running mean and variance in every forward pass while in train mode. Frozen
stages are therefore also kept in eval mode, whatever ``train()`` is called with.

Usage:
    encoder = load_encoder("checkpoints/resnet50_pretrained_best/best.pt")
    encoder.freeze()                      # train only the decoder
    features = encoder(images)            # list of 5 tensors, see the table above
    encoder.unfreeze(["layer3", "layer4"])  # later: fine-tune the deepest stages

Check a checkpoint from the command line:
    python -m src.colorization.encoder --checkpoint checkpoints/resnet50_pretrained_best/best.pt
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Union

import torch
from torch import nn

from src.models.factory import create_model, pretrained_models
from src.models.resnet import ResNet

STAGES = ("stem", "layer1", "layer2", "layer3", "layer4")

# The ResNets the encoder can be cut from: torchvision models (transfer learning) and our own
# from-scratch ResNets. ``resnet50_article`` qualifies only without attention blocks.
SUPPORTED_MODELS = ("resnet18_pretrained", "resnet50_pretrained", "resnet50_article",
                    "resnet18", "resnet34", "resnet50", "resnet101", "resnet152")

PathLike = Union[str, Path]


def _stage_channels(stage: nn.Sequential) -> int:
    """Output channels of a ResNet stage: those of the last batch norm of its last block."""
    last_block = stage[-1]
    norm = getattr(last_block, "bn3", None) or getattr(last_block, "bn2")
    return norm.num_features


class ResNetEncoder(nn.Module):
    """The stages of a ResNet classifier, returning every stage's feature map.

    Args:
        resnet: A torchvision ResNet (``conv1``, ``bn1``, ``relu``, ``maxpool``, ``layer1``…)
            or one of our from-scratch :class:`~src.models.resnet.ResNet` models (``stem``,
            ``layer1``…). Its ``avgpool`` and ``fc`` are not used.
    """

    def __init__(self, resnet: nn.Module) -> None:
        super().__init__()
        if isinstance(resnet, ResNet):
            # Our own ResNet: stem = conv + BN + ReLU + max pool in one Sequential.
            stem, pool = resnet.stem[:3], resnet.stem[3]
        elif all(hasattr(resnet, name) for name in ("conv1", "bn1", "relu", "maxpool")):
            stem, pool = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu), resnet.maxpool
        else:
            raise TypeError(f"Expected a ResNet, got {type(resnet).__name__}")

        self.stem = stem
        self.pool = pool  # no parameters; the max pool starts stage 1, as in the classifier
        self.layer1, self.layer2 = resnet.layer1, resnet.layer2
        self.layer3, self.layer4 = resnet.layer3, resnet.layer4

        stem_channels = self.stem[1].num_features  # the stem's batch norm
        self.channels: tuple[int, ...] = (stem_channels, *(
            _stage_channels(getattr(self, name)) for name in STAGES[1:]))
        self.frozen_stages: set[str] = set()

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return the feature maps of the 5 stages, from the finest (1/2) to the coarsest (1/32)."""
        stem = self.stem(x)
        layer1 = self.layer1(self.pool(stem))
        layer2 = self.layer2(layer1)
        layer3 = self.layer3(layer2)
        layer4 = self.layer4(layer3)
        return [stem, layer1, layer2, layer3, layer4]

    # ----- freezing -------------------------------------------------------------------------

    def freeze(self, stages: Optional[Iterable[str]] = None) -> "ResNetEncoder":
        """Stop training ``stages`` (default: all): no weight updates, BatchNorm statistics fixed."""
        for name in self._check_stages(stages):
            for parameter in getattr(self, name).parameters():
                parameter.requires_grad = False
            self.frozen_stages.add(name)
        return self.train(self.training)  # re-apply eval mode to the newly frozen stages

    def unfreeze(self, stages: Optional[Iterable[str]] = None) -> "ResNetEncoder":
        """Train ``stages`` again (default: all), e.g. ``["layer3", "layer4"]`` for fine-tuning."""
        for name in self._check_stages(stages):
            for parameter in getattr(self, name).parameters():
                parameter.requires_grad = True
            self.frozen_stages.discard(name)
        return self.train(self.training)

    def train(self, mode: bool = True) -> "ResNetEncoder":
        """Like ``nn.Module.train``, but frozen stages always stay in eval mode."""
        super().train(mode)
        for name in self.frozen_stages:
            getattr(self, name).eval()
        return self

    @staticmethod
    def _check_stages(stages: Optional[Iterable[str]]) -> list[str]:
        names = list(STAGES if stages is None else stages)
        unknown = [name for name in names if name not in STAGES]
        if unknown:
            raise ValueError(f"Unknown stages {unknown}; choose from {STAGES}")
        return names


def build_classifier(model_name: str, num_classes: int, model_kwargs: Optional[dict] = None) -> nn.Module:
    """Rebuild the classifier architecture an encoder is cut from, with untrained weights.

    ImageNet weights are not downloaded: the caller loads trained weights into the model anyway.
    """
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Model {model_name!r} cannot be used as the encoder; "
                         f"supported: {', '.join(SUPPORTED_MODELS)}")
    kwargs = dict(model_kwargs or {})
    if kwargs.get("use_attention"):
        raise ValueError("resnet50_article with attention blocks is not supported as the encoder")
    if model_name in pretrained_models():
        kwargs["pretrained"] = False
    return create_model(model_name, num_classes=num_classes, **kwargs)


def encoder_spec(checkpoint_path: PathLike) -> dict:
    """The architecture recorded in a classification checkpoint: model_name, num_classes, model_kwargs."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint.get("config") or {}
    return {"model_name": config.get("model_name"), "num_classes": config.get("num_classes"),
            "model_kwargs": dict(config.get("model_kwargs") or {})}


def load_encoder(checkpoint_path: PathLike, map_location: Union[str, torch.device] = "cpu") -> ResNetEncoder:
    """Build the encoder from a Milestone 1 classification checkpoint (``best.pt`` from ``train``).

    The checkpoint stores the weights and the config that built them, so the same architecture is
    rebuilt first (without downloading ImageNet weights: they would be overwritten), then the
    fine-tuned CUB weights are loaded into it. The 200-class last layer is loaded and then dropped.
    """
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    config = checkpoint.get("config") or {}
    try:
        model = build_classifier(config.get("model_name"), config.get("num_classes"), config.get("model_kwargs"))
    except ValueError as error:
        raise ValueError(f"{checkpoint_path}: {error}") from None
    model.load_state_dict(checkpoint["model_state"])
    return ResNetEncoder(model)


if __name__ == "__main__":
    import argparse

    from src.models.utils import count_parameters

    parser = argparse.ArgumentParser(description="Load an encoder from a checkpoint and print its feature maps.")
    parser.add_argument("--checkpoint", required=True, help="classification best.pt from Milestone 1")
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()

    encoder = load_encoder(args.checkpoint).eval()
    with torch.no_grad():
        features = encoder(torch.randn(2, 3, args.image_size, args.image_size))
    for stage, feature in zip(STAGES, features):
        print(f"{stage:7s} {tuple(feature.shape)}")

    total, trainable = count_parameters(encoder.freeze())
    print(f"{total:,} parameters; trainable after freeze(): {trainable:,}")
