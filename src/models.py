"""Task models for Census-KDD and CelebA, with optional dropout"""

from __future__ import annotations

import torch.nn as nn

from .config import DataConfig


class CensusMLP(nn.Module):
    """MLP for binary income classification on Census-KDD

    Take in_features from the dataset metadata because encoding settings
    can change the number of input features
    """

    def __init__(self, in_features: int, hidden=(64, 32), dropout_p: float | None = None):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for width in hidden:
            layers.append(nn.Linear(prev, width))
            layers.append(nn.ReLU())
            # expose dropout so reference and mitigation runs use the same model definition
            if dropout_p:
                layers.append(nn.Dropout(dropout_p))
            prev = width
        layers.append(nn.Linear(prev, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CelebACNN(nn.Module):
    """CNN for image classification, using flattened square images as input

    Reshape each image row to (channels, px, px), defaulting to 32x32 RGB
    Return num_classes logits per image
    """

    def __init__(self, px: int = 32, channels: int = 3, num_classes: int = 2,
                 dropout_p: float | None = None):
        super().__init__()
        self.px, self.channels = px, channels
        blocks: list[nn.Module] = []
        c_in = channels
        for c_out in (16, 32, 64):
            blocks += [nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(),
                       nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        spatial = px // 8                      # three pooling stages each halve the image width
        head: list[nn.Module] = [nn.Flatten(), nn.Linear(c_in * spatial * spatial, 64),
                                 nn.ReLU()]
        if dropout_p:
            head.append(nn.Dropout(dropout_p))
        head.append(nn.Linear(64, num_classes))
        self.classifier = nn.Sequential(*head)

    def forward(self, x):
        x = x.view(-1, self.channels, self.px, self.px)
        return self.classifier(self.features(x))


def build_model(
    cfg: DataConfig,
    in_features: int | None = None,
    dropout_p: float | None = None,
) -> nn.Module:
    """Build the task model for the configured dataset

    Census requires in_features from FeatureMeta.in_features
    CelebA infers the square RGB image size, defaulting to 32x32
    """
    if cfg.dataset == "census_kdd":
        if in_features is None:
            raise ValueError(
                "census_kdd needs in_features from the data metadata "
                "(FeatureMeta.in_features) — the one-hot width is not a constant."
            )
        return CensusMLP(in_features=in_features, dropout_p=dropout_p)
    if cfg.dataset == "celeba":
        # infer image width from the flattened RGB feature count
        px = int(round(((in_features or 3072) / 3) ** 0.5))
        return CelebACNN(px=px, dropout_p=dropout_p)
    raise ValueError(cfg.dataset)


def named_layers(model: nn.Module) -> list[str]:
    """Return parameter names in model order for leakage analysis and withholding

    Weights and biases have separate names
    """
    return [name for name, _ in model.named_parameters()]
