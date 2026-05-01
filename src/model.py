"""
model.py — CNN architectures for the Colored-MNIST shortcut experiments

Classes
-------
SimpleCNN          : lightweight 2-block CNN used in Tasks 1–3
ConvBNReLU         : Conv + BatchNorm + ReLU building block
StrongerSpatialCNN : deeper 3-block CNN used in Tasks 4B and 5
Task4BCNN          : alias for StrongerSpatialCNN (identical architecture)
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Task 1 / Task 3 model
# ---------------------------------------------------------------------------

class SimpleCNN(nn.Module):
    """
    Two-block convolutional classifier.

    Architecture
    ------------
    block1 : Conv(3→32, 3×3) → ReLU → MaxPool(2)
    block2 : Conv(32→64, 3×3) → ReLU → MaxPool(2)
    classifier : Flatten → Linear(64·7·7 → 128) → ReLU → Dropout(0.3) → Linear(128 → 10)

    Notes
    -----
    All ReLUs use inplace=False so that Grad-CAM backward passes can
    correctly access saved intermediate activations.  inplace=True
    silently corrupts those tensors and produces zero / wrong CAMs.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2, 2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=False),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# Task 4B / Task 5 building block
# ---------------------------------------------------------------------------

class ConvBNReLU(nn.Module):
    """Conv2d → BatchNorm2d → ReLU(inplace=False)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Task 4B / Task 5 model
# ---------------------------------------------------------------------------

class StrongerSpatialCNN(nn.Module):
    """
    Three-block CNN with batch normalisation and an explicit embedding layer.

    Architecture
    ------------
    block1 : ConvBNReLU(3→32) → ConvBNReLU(32→32) → MaxPool(2) → Dropout2d(0.05)
    block2 : ConvBNReLU(32→64) → ConvBNReLU(64→64) → MaxPool(2) → Dropout2d(0.08)
    block3 : ConvBNReLU(64→128) → ConvBNReLU(128→128) → Dropout2d(0.10)
    embedding : Flatten → Linear(128·7·7 → embedding_dim) → BN1d → ReLU → Dropout(0.35)
    classifier : Linear(embedding_dim → num_classes)

    Parameters
    ----------
    num_classes   : int, default 10
    embedding_dim : int, default 256

    Forward signature
    -----------------
    forward(x, return_features=False)
      return_features=False → logits                       (B, C)
      return_features=True  → (logits, embedding, fmap)
                               fmap is block3 output (B, 128, 7, 7)
                               used by attention regularisation and Grad-CAM
    """

    def __init__(self, num_classes: int = 10, embedding_dim: int = 256):
        super().__init__()
        self.block1 = nn.Sequential(
            ConvBNReLU(3, 32), ConvBNReLU(32, 32),
            nn.MaxPool2d(2), nn.Dropout2d(0.05),
        )
        self.block2 = nn.Sequential(
            ConvBNReLU(32, 64), ConvBNReLU(64, 64),
            nn.MaxPool2d(2), nn.Dropout2d(0.08),
        )
        self.block3 = nn.Sequential(
            ConvBNReLU(64, 128), ConvBNReLU(128, 128),
            nn.Dropout2d(0.10),
        )
        self.flatten = nn.Flatten()
        self.embedding = nn.Sequential(
            nn.Linear(128 * 7 * 7, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=False),
            nn.Dropout(0.35),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ):
        x    = self.block1(x)
        x    = self.block2(x)
        fmap = self.block3(x)               # (B, 128, 7, 7)
        h    = self.embedding(self.flatten(fmap))
        logits = self.classifier(h)
        if return_features:
            return logits, h, fmap
        return logits


# Alias used in Task 5 self-contained notebook
Task4BCNN = StrongerSpatialCNN

