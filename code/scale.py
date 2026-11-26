"""Core library: multiscale decomposition, band transplants, band degradations and
interventional lens metrics ("scale elasticity").

Conventions
-----------
* Images are float tensors in [0,1] (B,C,H,W). The per-channel image mean (DC) is kept
  outside all bands and is never manipulated, so interventions cannot act through global
  brightness or colour cast.
* Bands are indexed s = 1 (finest, most local) ... S (coarsest, most global).
  In code they are 0-based: band index b = s-1.
* Two decompositions are provided:  'fft' (ideal radial octave bands, orthogonal
  projections) and 'haar' (orthogonal Haar wavelet levels, spatially localised).
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------
# Decompositions
# ----------------------------------------------------------------------------------------
class FFTBands:
    """Ideal radial octave bands. Band 0: rho >= 0.25 cycles/px, band 1: [0.125, 0.25), ...
    last band: (0, 0.5 / 2**(S-1)). DC is excluded (handled as image mean)."""

    def __init__(self, size: int, n_bands: int, device="cpu"):
        self.size, self.S = size, n_bands
        f = torch.fft.fftfreq(size)
        rho = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
        masks = []
        for b in range(n_bands):
            hi = 0.5 / 2 ** b if b > 0 else 10.0
            lo = 0.5 / 2 ** (b + 1) if b < n_bands - 1 else 0.0
            m = (rho >= lo) & (rho < hi)
            if b == n_bands - 1:
                m = m & (rho > 0)
            masks.append(m)
        self.masks = torch.stack(masks).float().to(device)  # (S,H,W)
        assert torch.allclose(self.masks.sum(0)[rho > 0].cpu(), torch.ones(1)), "partition"

    def to(self, device):
        self.masks = self.masks.to(device)
        return self

    def split(self, x: torch.Tensor):
        """x (B,C,H,W) -> mean (B,C,1,1), bands (S,B,C,H,W)."""
        mean = x.mean(dim=(-2, -1), keepdim=True)
        X = torch.fft.fft2(x - mean)
        bands = torch.fft.ifft2(X[None] * self.masks[:, None, None]).real
        return mean, bands

    def project(self, x: torch.Tensor, b: int):
        X = torch.fft.fft2(x - x.mean(dim=(-2, -1), keepdim=True))
        return torch.fft.ifft2(X * self.masks[b]).real


class HaarBands:
    """Orthogonal Haar decomposition: band b = detail coefficients of level b+1
    (b < S-1); last band = level-(S-1) approximation minus its mean."""

    def __init__(self, size: int, n_bands: int, device="cpu"):
        assert size % 2 ** (n_bands - 1) == 0
        self.size, self.S = size, n_bands

    def to(self, device):
        return self

    @staticmethod
    def _approx(x, k):
        """Projection onto images constant on 2^k x 2^k blocks (full resolution)."""
        if k == 0:
            return x
        s = 2 ** k
        shp = x.shape
        a = F.avg_pool2d(x.reshape(-1, 1, shp[-2], shp[-1]), s)
        a = a.repeat_interleave(s, -2).repeat_interleave(s, -1)
        return a.reshape(shp)

    def split(self, x):
        mean = x.mean(dim=(-2, -1), keepdim=True)
        cur = x - mean
        approx = [cur] + [self._approx(cur, k) for k in range(1, self.S)]
        bands = [approx[k] - approx[k + 1] for k in range(self.S - 1)] + [approx[-1]]
        return mean, torch.stack(bands)

    def project(self, x, b):
        return self.split(x)[1][b]


def make_bands(kind: str, size: int, n_bands: int, device="cpu"):
    return {"fft": FFTBands, "haar": HaarBands}[kind](size, n_bands, device)


# ----------------------------------------------------------------------------------------
# Interventions
# ----------------------------------------------------------------------------------------
def band_noise(dec, like_band: torch.Tensor, b: int, gamma: float | torch.Tensor = 1.0,
               generator=None):
    """Band-limited Gaussian noise whose energy per (image, channel) equals gamma times
    the energy of `like_band` (B,C,H,W)."""
    eps = torch.randn(like_band.shape, device=like_band.device, generator=generator)
    n = dec.project(eps, b)
    e_target = like_band.pow(2).sum(dim=(-2, -1), keepdim=True).sqrt()
    e_noise = n.pow(2).sum(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-8)
    if not torch.is_tensor(gamma):
        gamma = torch.tensor(gamma, device=like_band.device)
    gamma = gamma.reshape(-1, *([1] * (like_band.dim() - 1))) if gamma.dim() > 0 else gamma
    return n * (gamma * e_target / e_noise)


def compose(mean, bands):
    return mean + bands.sum(0)


def degrade(dec, x, kill, gamma=1.0, mode="noise", generator=None):
    """Destroy the information in bands `kill` (iterable of band indices).
    mode='noise': replace the band by band-limited noise of matched energy (x gamma).
    mode='zero' : remove the band.
    Returns degraded image (B,C,H,W)."""
    mean, bands = dec.split(x)
    bands = bands.clone()
    for b in kill:
        if mode == "noise":
            bands[b] = band_noise(dec, bands[b], b, gamma, generator)
        else:
            bands[b] = 0
    return compose(mean, bands)


def transplant(dec, x, donor, b):
    """Replace band b of x by band b of donor."""
    return x - dec.project(x, b) + dec.project(donor, b)


# ----------------------------------------------------------------------------------------
# Lens measurement
# ----------------------------------------------------------------------------------------
@torch.no_grad()
def _probs(model, x, bs=256):
    out = []
    for i in range(0, len(x), bs):
        out.append(F.softmax(model(x[i:i + bs]).float(), -1))
    return torch.cat(out)


@torch.no_grad()
def lens(model, dec, x, donors_list, y=None, bs=256):
    """Interventional lens. For each sample and band, transplant the band from each donor
    batch in `donors_list` (list of tensors aligned with x) and measure
      tv   : total-variation distance between output distributions  (label-free)
      flip : top-1 change indicator                                  (label-free)
      dloss: increase in cross-entropy of the true label (if y given)
    Returns dict of tensors (N,S) averaged over donors, plus base probs."""
    p0 = _probs(model, x, bs)
    top0 = p0.argmax(-1)
    S = dec.S
    N = len(x)
    tv = torch.zeros(N, S, device=x.device)
    flip = torch.zeros(N, S, device=x.device)
    dloss = torch.zeros(N, S, device=x.device)
    for donors in donors_list:
        for b in range(S):
            xt = transplant(dec, x, donors, b)
            p = _probs(model, xt, bs)
            tv[:, b] += 0.5 * (p - p0).abs().sum(-1)
            flip[:, b] += (p.argmax(-1) != top0).float()
            if y is not None:
                dloss[:, b] += (-torch.log(p.gather(1, y[:, None]).clamp_min(1e-12))
                                + torch.log(p0.gather(1, y[:, None]).clamp_min(1e-12))).squeeze(1)
    k = len(donors_list)
    out = {"tv": tv / k, "flip": flip / k, "p0": p0}
    if y is not None:
        out["dloss"] = dloss / k
    return out


def grad_lens(model, dec, x, y=None, bs=128):
    """Gradient (attribution) lens of the research plan: E_s = |<dL/dx_s, x_s>|,
    L = cross-entropy of true label (or predicted label if y is None)."""
    outs = []
    for i in range(0, len(x), bs):
        xi = x[i:i + bs].clone().requires_grad_(True)
        logits = model(xi)
        yi = logits.argmax(-1) if y is None else y[i:i + bs]
        loss = F.cross_entropy(logits.float(), yi, reduction="sum")
        g, = torch.autograd.grad(loss, xi)
        _, bands = dec.split(xi.detach())
        e = (g[None] * bands).sum(dim=(2, 3, 4)).abs().T  # (B,S)
        outs.append(e.detach())
    return torch.cat(outs)


def normalize(r, eps=1e-12):
    s = r.sum(-1, keepdim=True)
    S = r.shape[-1]
    p = r / s.clamp_min(eps)
    return torch.where(s > eps, p, torch.full_like(p, 1.0 / S))


def lens_stats(p):
    """p (N,S) normalised reliance -> per-sample focus mu (1..S) and depth H."""
    S = p.shape[-1]
    idx = torch.arange(1, S + 1, device=p.device, dtype=p.dtype)
    mu = (p * idx).sum(-1)
    H = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)
    return mu, H
