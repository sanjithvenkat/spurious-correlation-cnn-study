"""
data_utils.py — Colored-MNIST dataset construction (Task 0)

Defines:
  - COLOR_MAP, HARD_COLOR_MAP, COLOR_NAMES
  - add_color_variation()
  - colorize()
  - colorize_with_mask()
  - build_dataset()
  - build_dataset_with_masks()
  - ColoredMNIST
  - ColoredMNISTWithMask
"""

import random
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets


# ---------------------------------------------------------------------------
# Color definitions
# ---------------------------------------------------------------------------

COLOR_MAP = {
    0: (220, 20,  20),   # Red
    1: (20,  200, 20),   # Green
    2: (20,  20,  220),  # Blue
    3: (220, 220, 20),   # Yellow
    4: (180, 20,  180),  # Magenta
    5: (20,  200, 200),  # Cyan
    6: (220, 120, 20),   # Orange
    7: (120, 20,  220),  # Purple
    8: (20,  120, 220),  # Sky Blue
    9: (220, 20,  120),  # Pink
}

# Hard set uses a fixed opposite mapping — deterministic inversion
# digit 0 gets digit 5's color, digit 1 gets digit 6's color, etc.
HARD_COLOR_MAP = {
    0: COLOR_MAP[5],   # 0 → Cyan     (was Red)
    1: COLOR_MAP[6],   # 1 → Orange   (was Green)
    2: COLOR_MAP[7],   # 2 → Purple   (was Blue)
    3: COLOR_MAP[8],   # 3 → Sky Blue (was Yellow)
    4: COLOR_MAP[9],   # 4 → Pink     (was Magenta)
    5: COLOR_MAP[0],   # 5 → Red      (was Cyan)
    6: COLOR_MAP[1],   # 6 → Green    (was Orange)
    7: COLOR_MAP[2],   # 7 → Blue     (was Purple)
    8: COLOR_MAP[3],   # 8 → Yellow   (was Sky Blue)
    9: COLOR_MAP[4],   # 9 → Magenta  (was Pink)
}

COLOR_NAMES = {
    0: 'Red', 1: 'Green', 2: 'Blue', 3: 'Yellow', 4: 'Magenta',
    5: 'Cyan', 6: 'Orange', 7: 'Purple', 8: 'Sky Blue', 9: 'Pink'
}


# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------

def add_color_variation(color, variation=20):
    """Small noise so images aren't pixel-identical, but color identity stays clear."""
    r, g, b = color
    r = int(np.clip(r + np.random.randint(-variation, variation + 1), 0, 255))
    g = int(np.clip(g + np.random.randint(-variation, variation + 1), 0, 255))
    b = int(np.clip(b + np.random.randint(-variation, variation + 1), 0, 255))
    return (r, g, b)


def half_color(color):
    return (color[0] // 2, color[1] // 2, color[2] // 2)


# ---------------------------------------------------------------------------
# Colorization
# ---------------------------------------------------------------------------

def colorize(img_array, digit, is_hard=False, bias=0.99):
    """
    Colorize a 28x28 grayscale MNIST image with a digit-correlated color.

    Color is applied to BOTH foreground (stroke) AND background (tinted half-brightness).
    This floods every pixel with color, maximising the spurious signal.

    Parameters
    ----------
    img_array : np.ndarray (28, 28), uint8
    digit     : int — the true digit label
    is_hard   : bool — if True, use the inverted HARD_COLOR_MAP
    bias      : float — probability of assigning the correct color (easy set only)

    Returns
    -------
    rgb : np.ndarray (28, 28, 3), uint8
    """
    rgb = np.zeros((28, 28, 3), dtype=np.uint8)

    if not is_hard:
        if random.random() < bias:
            base_color = COLOR_MAP[digit]
        else:
            other = random.choice([d for d in range(10) if d != digit])
            base_color = COLOR_MAP[other]
    else:
        base_color = HARD_COLOR_MAP[digit]

    fg_color = add_color_variation(base_color, variation=20)
    bg_color = half_color(fg_color)   # 50% brightness background tint

    foreground_mask = img_array > 128
    rgb[foreground_mask]  = fg_color
    rgb[~foreground_mask] = bg_color

    return rgb


def colorize_with_mask(img_array, digit, is_hard=False, bias=0.99):
    """
    Same as colorize(), but also returns the binary foreground mask.

    Returns
    -------
    rgb  : np.ndarray (28, 28, 3), uint8
    mask : np.ndarray (28, 28), float32  — 1.0 on stroke pixels, 0.0 elsewhere
    """
    rgb = np.zeros((28, 28, 3), dtype=np.uint8)

    if not is_hard:
        base = COLOR_MAP[digit] if random.random() < bias else COLOR_MAP[random.choice([d for d in range(10) if d != digit])]
    else:
        base = HARD_COLOR_MAP[digit]

    fg = add_color_variation(base, 20)
    bg = half_color(fg)
    mask = img_array > 128
    rgb[mask]  = fg
    rgb[~mask] = bg
    return rgb, mask.astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset builders
# ---------------------------------------------------------------------------

def build_dataset(mnist_data, is_hard=False, bias=0.99):
    """
    Build a full Colored-MNIST numpy dataset (no masks).

    Returns
    -------
    images : np.ndarray (N, 28, 28, 3), uint8
    labels : np.ndarray (N,), int
    """
    images, labels = [], []
    for img, label in mnist_data:
        images.append(colorize(np.array(img), int(label), is_hard=is_hard, bias=bias))
        labels.append(int(label))
    return np.array(images), np.array(labels)


def build_dataset_with_masks(mnist_data, is_hard=False, bias=0.99):
    """
    Build a full Colored-MNIST numpy dataset with per-pixel stroke masks.

    Returns
    -------
    images : np.ndarray (N, 28, 28, 3), uint8
    labels : np.ndarray (N,), int
    masks  : np.ndarray (N, 28, 28), float32
    """
    images, labels, masks = [], [], []
    for img, label in mnist_data:
        rgb, mask = colorize_with_mask(np.array(img), int(label), is_hard=is_hard, bias=bias)
        images.append(rgb)
        labels.append(int(label))
        masks.append(mask)
    return np.array(images), np.array(labels), np.array(masks)


# ---------------------------------------------------------------------------
# PyTorch Dataset classes
# ---------------------------------------------------------------------------

class ColoredMNIST(Dataset):
    """Dataset without stroke masks (used in Tasks 1–3)."""

    def __init__(self, images, labels):
        self.images = torch.FloatTensor(images).permute(0, 3, 1, 2) / 255.0
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.images[i], self.labels[i]


class ColoredMNISTWithMask(Dataset):
    """Dataset with stroke masks (used in Tasks 4B and 5)."""

    def __init__(self, images, labels, masks):
        self.images = torch.FloatTensor(images).permute(0, 3, 1, 2) / 255.0
        self.labels = torch.LongTensor(labels)
        self.masks  = torch.FloatTensor(masks).unsqueeze(1)   # (N, 1, 28, 28)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.images[i], self.labels[i], self.masks[i]

