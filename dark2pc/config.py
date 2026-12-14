from dataclasses import dataclass, field


@dataclass(frozen=True)
class WarpNoiseConfig:
    """How a dark image becomes a Warped Pair."""

    # Each corner of copy A moves by up to this fraction of the image width/height.
    # Keep it below ~0.25 so the warped quadrilateral stays convex.
    max_corner_offset: float = 0.12
    # Noise std = sqrt(shot * x + read**2) on a [0, 1] image: x-dependent (shot) + constant (read).
    shot_noise: float = 0.002
    read_noise: float = 0.005
    # Pixels this close to the border of either copy are left out of the overlap mask.
    mask_margin_px: int = 8


@dataclass(frozen=True)
class LossConfig:
    """Consistency Loss settings."""

    w_response: float = 1.0
    w_descriptor: float = 1.0
    n_points: int = 256  # N points sampled in A for the descriptor term
    temperature: float = 0.1  # InfoNCE temperature
    # Negatives closer than this (px, in A) to the positive are skipped: neighbouring
    # pixels share almost the same descriptor, so they are not real negatives.
    neg_min_dist_px: float = 8.0
    dog_sigma1: float = 1.0
    dog_sigma2: float = 1.6
    # Sampling weight = |DoG response| normalised + this share of uniform, so flat areas
    # can still be drawn (otherwise the model could hide there).
    uniform_share: float = 0.1


@dataclass(frozen=True)
class ZeroDCEWeights:
    """Weights of Zero-DCE's four losses. The defaults are those of Zero-DCE's original lowlight_train.py."""

    tv: float = 200.0
    spa: float = 1.0
    color: float = 5.0
    exp: float = 10.0


@dataclass(frozen=True)
class TrainConfig:
    """Fine-tuning settings. Learning rate, decay and clipping follow Zero-DCE's original lowlight_train.py."""

    weights_path: str  # Zero-DCE's snapshots/Epoch99.pth
    epochs: int = 20
    batch_size: int = 8
    image_size: int = 256
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 0.1
    seed: int = 0
    freeze_curves: bool = False  # True: only the Denoising Branch is trained
    # Largest change the Denoising Branch can make to a pixel value in [0, 1] (None: no limit).
    # A checkpoint must be loaded with the value it was trained with.
    max_correction: float | None = 0.1
    log_every: int = 10  # steps per row of log.csv
    save_every: int = 50  # steps between saves of latest.pt
    num_workers: int = 0
    warp: WarpNoiseConfig = field(default_factory=WarpNoiseConfig)
    consistency: LossConfig = field(default_factory=LossConfig)
    # Architecture-only keeps the original objective; the two variants with the
    # Consistency Loss use the reduced weights (untuned starting values).
    original_weights: ZeroDCEWeights = field(default_factory=ZeroDCEWeights)
    reduced_weights: ZeroDCEWeights = field(default_factory=lambda: ZeroDCEWeights(20.0, 0.1, 0.5, 1.0))
