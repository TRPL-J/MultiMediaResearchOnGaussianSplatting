"""LOL-v1 low-light images. Only the `low` folder is ever opened: no well-lit image enters training."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png"}
# split -> folder under the LOL root. 'eval' is the held-out set, never trained on.
_SPLIT_DIRS = {"train": "our485", "eval": "eval15"}


def lol_low_paths(root, split):
    """Sorted paths of the low-light images of one LOL-v1 split ('train' or 'eval')."""
    if split not in _SPLIT_DIRS:
        raise ValueError(f"split must be one of {sorted(_SPLIT_DIRS)}, got {split!r}")
    folder = Path(root) / _SPLIT_DIRS[split] / "low"
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)
    if not paths:
        raise FileNotFoundError(f"no images in {folder}")
    return paths


def load_image(path):
    """One image as a float tensor (3, H, W) in [0, 1]."""
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_lol_low(root, split, limit=None):
    """List of (3, H, W) tensors for one split. Images may differ in size, so no stacking."""
    paths = lol_low_paths(root, split)[:limit]
    return [load_image(p) for p in paths]
