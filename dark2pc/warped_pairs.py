"""Warped Pairs: two copies of one dark image, related by a known homography, with independent noise.

Copy A is the original image plus noise. Copy B is the same image warped by a random
perspective transform, plus *independent* noise. The homography `h_ab` maps a pixel (x, y)
of A to its position in B, so every correspondence is known without any well-lit image.

Coordinates are pixel indices (the first pixel centre is (0, 0)), as in kornia with
align_corners=True. COLMAP/pycolmap keypoints are shifted by 0.5 from these.
"""

from typing import NamedTuple

import torch
from kornia.geometry.transform import get_perspective_transform, warp_perspective

from .config import WarpNoiseConfig


class WarpedPair(NamedTuple):
    a: torch.Tensor  # (B, 3, H, W) noisy copy A
    b: torch.Tensor  # (B, 3, H, W) noisy, warped copy B
    h_ab: torch.Tensor  # (B, 3, 3) maps A pixels to B pixels
    mask: torch.Tensor  # (B, 1, H, W) 1 where an A pixel has a valid counterpart in B


def _generator(seed):
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    return g


def project(points_xy, h):
    """Apply homographies. points_xy (B, N, 2), h (B, 3, 3) -> (B, N, 2)."""
    ones = torch.ones_like(points_xy[..., :1])
    p = torch.cat([points_xy, ones], dim=-1) @ h.transpose(1, 2)
    return p[..., :2] / p[..., 2:3]


def pixel_grid(h, w, device=None):
    """(H*W, 2) pixel coordinates (x, y), row-major."""
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=torch.float32, device=device),
        torch.arange(w, dtype=torch.float32, device=device),
        indexing="ij",
    )
    return torch.stack([xs, ys], dim=-1).reshape(-1, 2)


def overlap_mask(h_ab, height, width, margin):
    """(B, 1, H, W) float mask: A pixels that are `margin` px inside A and whose image in B is `margin` px inside B."""
    b = h_ab.shape[0]
    grid = pixel_grid(height, width, h_ab.device).unsqueeze(0).expand(b, -1, -1)
    proj = project(grid, h_ab)

    def inside(p):
        x, y = p[..., 0], p[..., 1]
        return (x >= margin) & (x <= width - 1 - margin) & (y >= margin) & (y <= height - 1 - margin)

    m = inside(grid) & inside(proj)
    return m.reshape(b, 1, height, width).float()


def add_noise(x, generator, shot, read):
    """Signal-dependent (shot) plus constant (read) Gaussian noise, clipped to [0, 1]."""
    std = torch.sqrt(shot * x.clamp(min=0) + read**2)
    noise = torch.randn(x.shape, generator=generator, dtype=x.dtype) * std.cpu()
    return (x + noise.to(x.device)).clamp(0, 1)


def make_warped_pair(images, seed, cfg=WarpNoiseConfig()):
    """Build Warped Pairs from a batch of dark images (B, 3, H, W) in [0, 1].

    The same `seed` and the same images always give the same pair (the random numbers are
    drawn on the CPU, so the result does not depend on the device).
    """
    if images.ndim != 4:
        raise ValueError(f"expected (B, 3, H, W), got {tuple(images.shape)}")
    g = _generator(seed)
    bsz, _, h, w = images.shape
    dev = images.device

    corners_a = torch.tensor([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=torch.float32)
    scale = torch.tensor([w, h], dtype=torch.float32)
    offsets = (torch.rand(bsz, 4, 2, generator=g) * 2 - 1) * cfg.max_corner_offset * scale
    corners_a = corners_a.unsqueeze(0).expand(bsz, -1, -1)
    h_ab = get_perspective_transform(corners_a, corners_a + offsets).to(dev)

    warped = warp_perspective(images, h_ab, dsize=(h, w), align_corners=True)
    a = add_noise(images, g, cfg.shot_noise, cfg.read_noise)
    b = add_noise(warped, g, cfg.shot_noise, cfg.read_noise)
    mask = overlap_mask(h_ab, h, w, cfg.mask_margin_px)
    return WarpedPair(a, b, h_ab, mask)
