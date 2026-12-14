"""Consistency Loss: SIFT-like agreement between the two enhanced copies of a Warped Pair.

Two terms, both using kornia's differentiable SIFT building blocks:

* Response term: the DoG response of A must equal the DoG response of B, warped back into
  A's frame (masked L1 over the overlap). "Keypoints appear where they should."
* Descriptor term: dense SIFT descriptors at N points of A and at their images in B. An
  InfoNCE loss makes each point's descriptor match its own counterpart and differ from
  the other points'. This term is what stops a flat (collapsed) image from winning.
"""

import torch
import torch.nn.functional as F
from kornia.color import rgb_to_grayscale
from kornia.feature import DenseSIFTDescriptor, dog_response_single
from kornia.geometry.transform import warp_perspective

from .config import LossConfig
from .warped_pairs import project

_dense_sift = {}


def _sift(device):
    key = str(device)
    if key not in _dense_sift:
        _dense_sift[key] = DenseSIFTDescriptor().to(device)
    return _dense_sift[key]


def _read_descriptors(desc_map, xy, offset):
    """Bilinearly read descriptors at pixel positions xy (B, N, 2) -> (B, N, 128), L2-normalised.

    `desc_map` (B, 128, Hd, Wd) is smaller than the image by `offset` px on each side (SIFT
    needs a full patch around each point), so image pixel x is map index x - offset.
    """
    _, _, hd, wd = desc_map.shape
    x = (xy[..., 0] - offset[1]) / max(wd - 1, 1) * 2 - 1
    y = (xy[..., 1] - offset[0]) / max(hd - 1, 1) * 2 - 1
    grid = torch.stack([x, y], dim=-1).unsqueeze(2)  # (B, N, 1, 2)
    out = F.grid_sample(desc_map, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return F.normalize(out.squeeze(-1).transpose(1, 2), dim=-1, eps=1e-8)


def response_term(ra, rb, h_ab, mask):
    """Masked L1 between A's DoG response and B's response warped into A's frame."""
    h_ba = torch.linalg.inv(h_ab)
    rb_in_a = warp_perspective(rb, h_ba, dsize=ra.shape[-2:], align_corners=True)
    return ((ra - rb_in_a).abs() * mask).sum() / mask.sum().clamp(min=1)


def sample_points(ra, mask, n, uniform_share, generator=None):
    """Pick n pixel positions per image from the valid mask, biased toward high |DoG response|.

    Returns (B, n, 2) as (x, y). Sampling is not differentiated.
    """
    b, _, h, w = ra.shape
    weight = ra.detach().abs().reshape(b, -1) * mask.reshape(b, -1)
    weight = weight / weight.sum(dim=1, keepdim=True).clamp(min=1e-12)
    uniform = mask.reshape(b, -1) / mask.reshape(b, -1).sum(dim=1, keepdim=True).clamp(min=1)
    prob = (1 - uniform_share) * weight + uniform_share * uniform
    # Rows with an empty mask would have all-zero probability; fall back to uniform over pixels.
    empty = prob.sum(dim=1) <= 0
    prob[empty] = 1.0 / (h * w)
    idx = torch.multinomial(prob, n, replacement=False, generator=generator)
    return torch.stack([(idx % w).float(), (idx // w).float()], dim=-1)


def descriptor_term(ga, gb, ra, h_ab, mask, cfg, generator=None):
    """InfoNCE between descriptors at sampled A points and their images in B (symmetric)."""
    sift = _sift(ga.device)
    da, db = sift(ga), sift(gb)
    off = ((ga.shape[-2] - da.shape[-2]) / 2, (ga.shape[-1] - da.shape[-1]) / 2)  # (dy, dx)

    pa = sample_points(ra, mask, cfg.n_points, cfg.uniform_share, generator)
    pb = project(pa, h_ab)
    fa, fb = _read_descriptors(da, pa, off), _read_descriptors(db, pb, off)

    logits = fa @ fb.transpose(1, 2) / cfg.temperature  # (B, N, N), diagonal = positives
    n = pa.shape[1]
    dist = torch.cdist(pa, pa)
    eye = torch.eye(n, dtype=torch.bool, device=logits.device).unsqueeze(0)
    skip = (dist < cfg.neg_min_dist_px) & ~eye  # too close to the positive to count as a negative
    logits = logits.masked_fill(skip, float("-inf"))
    labels = torch.arange(n, device=logits.device).expand(logits.shape[0], -1)
    loss_ab = F.cross_entropy(logits.reshape(-1, n), labels.reshape(-1))
    loss_ba = F.cross_entropy(logits.transpose(1, 2).reshape(-1, n), labels.reshape(-1))
    return 0.5 * (loss_ab + loss_ba)


def consistency_loss(enh_a, enh_b, h_ab, mask, cfg=LossConfig(), generator=None):
    """Consistency Loss on a Warped Pair of *enhanced* images (B, 3, H, W) in [0, 1].

    Returns (total, parts) where `parts` holds each weighted term, detached, for logging.
    """
    ga, gb = rgb_to_grayscale(enh_a), rgb_to_grayscale(enh_b)
    ra = dog_response_single(ga, cfg.dog_sigma1, cfg.dog_sigma2)
    rb = dog_response_single(gb, cfg.dog_sigma1, cfg.dog_sigma2)

    l_resp = response_term(ra, rb, h_ab, mask)
    l_desc = descriptor_term(ga, gb, ra, h_ab, mask, cfg, generator)
    total = cfg.w_response * l_resp + cfg.w_descriptor * l_desc
    parts = {"response": (cfg.w_response * l_resp).detach(), "descriptor": (cfg.w_descriptor * l_desc).detach()}
    return total, parts
