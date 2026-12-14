"""Fine-tunes one Enhancer Variant from the pretrained Zero-DCE weights, on dark images only.

The Zero-DCE code is not part of this package: its folder must be on sys.path, and its
losses are passed in as `zero_dce_losses(enhanced, original, curves) -> {name: scalar}`
with the names tv, spa, color and exp (unweighted).
"""

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .consistency_loss import consistency_loss
from .warped_pairs import make_warped_pair

# variant -> (has the Denoising Branch, uses the Consistency Loss)
VARIANTS = {"full": (True, True), "loss_only": (False, True), "architecture_only": (True, False)}


class _DarkImages(torch.utils.data.Dataset):
    def __init__(self, paths, size):
        self.paths, self.size = list(paths), size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB").resize((self.size, self.size), Image.LANCZOS)
        return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)


def _build(variant, cfg, device):
    from nimbus import NimbusCNN  # from the Zero-DCE folder

    net = NimbusCNN(use_denoiser=VARIANTS[variant][0], max_correction=cfg.max_correction)
    net.load_zero_dce_weights(cfg.weights_path)
    return net.to(device)


def myloss_terms():
    """The real `zero_dce_losses`, built from the Zero-DCE folder's Myloss.py (needs a GPU)."""
    import Myloss

    color, spa, exp, tv = Myloss.L_color(), Myloss.L_spa(), Myloss.L_exp(16, 0.6), Myloss.L_TV()

    def terms(enhanced, original, curves):
        return {"tv": tv(curves), "spa": spa(enhanced, original).mean(),
                "color": color(enhanced).mean(), "exp": exp(enhanced).mean()}

    return terms


def _losses(net, x, variant, cfg, step, zero_dce_losses):
    """Weighted loss terms for one batch of dark images."""
    if VARIANTS[variant][1]:
        weights = cfg.reduced_weights
        pair = make_warped_pair(x, seed=cfg.seed * 1_000_003 + step, cfg=cfg.warp)
        _, enh_a, curves = net(pair.a)
        _, enh_b, _ = net(pair.b)
        original, enhanced = pair.a, enh_a
        total, parts = consistency_loss(enh_a, enh_b, pair.h_ab, pair.mask, cfg.consistency)
    else:
        weights = cfg.original_weights
        _, enhanced, curves = net(x)
        original, total, parts = x, 0.0, {}
    raw = zero_dce_losses(enhanced, original, curves)
    terms = {name: getattr(weights, name) * value for name, value in raw.items()}
    total = total + sum(terms.values())
    return total, {**{k: v.detach() for k, v in terms.items()}, **parts}


def _atomic_save(obj, path):
    """A reset during a write must not leave a half-written file behind."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _write_log(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(variant, config, image_paths, run_dir, zero_dce_losses):
    """Train `variant` and return the best checkpoint as {"id", "path", "loss"}."""
    cfg = config
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)

    net = _build(variant, cfg, device)
    net.train()
    if cfg.freeze_curves:
        if not VARIANTS[variant][0]:
            raise ValueError(f"{variant} with frozen curves has nothing to train")
        for name, p in net.named_parameters():
            p.requires_grad = name.startswith("denoiser.")
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    data = _DarkImages(image_paths, cfg.image_size)

    latest = run_dir / "latest.pt"
    # Everything needed to continue exactly where a Colab reset stopped us.
    state = {"variant": variant, "epoch": 0, "batch": 0, "step": 0,
             "rows": [], "pending": [], "epoch_totals": [], "epoch_losses": []}
    if latest.exists():
        saved = torch.load(latest, map_location=device, weights_only=True)
        if saved["state"]["variant"] != variant:
            raise ValueError(f"{run_dir} holds a {saved['state']['variant']} run, not {variant}")
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]

    def save():
        _atomic_save({"model": net.state_dict(), "optimizer": optimizer.state_dict(), "state": state}, latest)
        _write_log(run_dir / "log.csv", state["rows"])

    def flush():
        """Turn the steps since the last row into one row of means."""
        pending = state["pending"]
        if pending:
            means = {k: sum(p[k] for p in pending) / len(pending) for k in pending[0]}
            state["rows"].append({"epoch": state["epoch"], "step": state["step"], **means})
            state["pending"] = []

    while state["epoch"] < cfg.epochs:
        epoch = state["epoch"]
        # The order depends only on seed and epoch, so a resumed run sees the same batches.
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(cfg.seed + epoch)).tolist()
        loader = torch.utils.data.DataLoader(data, batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                                             sampler=order[state["batch"] * cfg.batch_size:], drop_last=True)
        for x in loader:
            torch.manual_seed(cfg.seed * 1_000_003 + state["step"])  # point sampling in the loss
            total, terms = _losses(net, x.to(device), variant, cfg, state["step"], zero_dce_losses)
            optimizer.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
            optimizer.step()
            state["batch"] += 1
            state["step"] += 1
            state["epoch_totals"].append(total.item())
            state["pending"].append({"total": total.item(), **{k: v.item() for k, v in terms.items()}})
            if state["step"] % cfg.log_every == 0:
                flush()
            if state["step"] % cfg.save_every == 0:
                save()
        flush()
        _atomic_save({"model": net.state_dict(), "variant": variant}, run_dir / f"epoch_{epoch:03d}.pt")
        totals = state["epoch_totals"]
        state["epoch_losses"].append(sum(totals) / len(totals))
        state.update(epoch=epoch + 1, batch=0, epoch_totals=[])
        save()

    losses = state["epoch_losses"]
    best = min(range(len(losses)), key=losses.__getitem__)
    path = run_dir / f"epoch_{best:03d}.pt"
    return {"id": path.stem, "path": str(path), "loss": losses[best]}
