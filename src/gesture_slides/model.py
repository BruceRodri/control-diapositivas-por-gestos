from __future__ import annotations

import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class GestureCNN(nn.Module):
    """ImageNet-pretrained MobileNet CNN adapted to the gesture classes."""

    def __init__(self, num_classes: int, pretrained: bool = False) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.network = mobilenet_v3_small(weights=weights)
        in_features = self.network.classifier[-1].in_features
        self.network.classifier[-1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.network(x)
