"""Nimbus-CNN: Zero-DCE's curve network followed by an SRResNet denoising branch.

Zero-DCE (model.py) brightens a dark image with 8 learned curves, which also
amplify sensor noise. Nimbus-CNN feeds the brightened image to an SRResNet
(adapted from Deep-Restore-PyTorch's model.py) that predicts a residual noise
correction, which is added back:

    enhanced = curves(x)
    output   = clamp(enhanced + denoiser(enhanced), 0, 1)

With max_correction = c the residual is c * tanh(denoiser(enhanced)), so the
branch can move a pixel value by at most c.

The denoiser's last conv starts at zero, so an untrained Nimbus-CNN gives
exactly the same output as the Off-the-shelf Zero-DCE.

Nimbus-CNN subclasses Zero-DCE's network, so its curve layers keep their
original names (e_conv1 ... e_conv7) and Epoch99.pth loads into them unchanged.
"""

import torch
import torch.nn as nn

from model import enhance_net_nopool


# --- SRResNet building blocks (from Deep-Restore-PyTorch's model.py) ---------

class ConvBlock(nn.Module):
    """Conv -> BatchNorm -> (optional) LeakyReLU."""

    def __init__(self, ni, no, ks, stride=1, pad=1, use_act=True):
        super(ConvBlock, self).__init__()
        self.use_act = use_act
        self.conv = nn.Conv2d(ni, no, ks, stride=stride, padding=pad)
        self.bn = nn.BatchNorm2d(no)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        op = self.bn(self.conv(x))
        return self.act(op) if self.use_act else op


class ResBlock(nn.Module):
    """Two ConvBlocks with a skip connection: x + F(x)."""

    def __init__(self, ni, no, ks):
        super(ResBlock, self).__init__()
        self.block1 = ConvBlock(ni, no, ks)
        self.block2 = ConvBlock(ni, no, ks, use_act=False)

    def forward(self, x):
        return x + self.block2(self.block1(x))


class SRResnet(nn.Module):
    """Image in, same-size image out.

    `output_channels` is the feature width inside the network (not the
    number of output image channels); the output has `input_channels`.
    """

    def __init__(self, input_channels, output_channels, res_layers=16):
        super(SRResnet, self).__init__()

        self.conv1 = nn.Conv2d(input_channels, output_channels, kernel_size=3, stride=1, padding=1)
        self.act = nn.LeakyReLU(0.2, inplace=True)

        _resl = [ResBlock(output_channels, output_channels, 3) for i in range(res_layers)]
        self.resl = nn.Sequential(*_resl)

        self.conv2 = ConvBlock(output_channels, output_channels, 3, use_act=False)
        self.conv3 = nn.Conv2d(output_channels, input_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, input):
        _op1 = self.act(self.conv1(input))
        _op2 = self.conv2(self.resl(_op1))
        op = self.conv3(torch.add(_op1, _op2))
        return op


# --- Nimbus-CNN ---------------------------------------------------------------

class NimbusCNN(enhance_net_nopool):
    """Zero-DCE curves, then an optional SRResNet residual denoiser.

    use_denoiser=False gives plain Zero-DCE (the Off-the-shelf Enhancer and
    the Loss-only variant); True adds the Denoising Branch (Architecture-only
    and Full variants).
    """

    def __init__(self, use_denoiser=True, res_layers=16, width=64, max_correction=None):
        super(NimbusCNN, self).__init__()
        self.use_denoiser = use_denoiser
        self.max_correction = max_correction
        if use_denoiser:
            self.denoiser = SRResnet(3, width, res_layers)
            # Zero-init the last conv: the branch outputs 0 until it is trained,
            # so Nimbus-CNN starts out identical to the pretrained Zero-DCE.
            nn.init.zeros_(self.denoiser.conv3.weight)
            nn.init.zeros_(self.denoiser.conv3.bias)

    def forward(self, x):
        # Same return signature as Zero-DCE, so lowlight_train.py and its
        # losses (L_TV uses r) work unchanged.
        enhance_image_1, enhance_image, r = super(NimbusCNN, self).forward(x)
        if self.use_denoiser:
            residual = self.denoiser(enhance_image)
            if self.max_correction is not None:
                residual = self.max_correction * torch.tanh(residual)
            enhance_image = enhance_image + residual
        enhance_image = torch.clamp(enhance_image, 0.0, 1.0)
        return enhance_image_1, enhance_image, r

    def load_zero_dce_weights(self, path, map_location="cpu"):
        """Load Zero-DCE's pretrained curve weights (e.g. snapshots/Epoch99.pth).

        Only the denoiser's weights may be missing; anything else is an error.
        """
        state = torch.load(path, map_location=map_location)
        missing, unexpected = self.load_state_dict(state, strict=False)
        bad = [k for k in missing if not k.startswith("denoiser.")]
        if bad or unexpected:
            raise RuntimeError(f"Weights don't match Zero-DCE: missing={bad}, unexpected={list(unexpected)}")
        return self
