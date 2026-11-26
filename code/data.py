"""Data access for CIFAR-10 (+10.1, 10.2, 10-C) from the local cache."""
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".runtime" / "paper-data"
C10C = ROOT / ".runtime" / "data" / "cifar10c" / "CIFAR-10-C"

CORRUPTIONS = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
               "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
               "elastic_transform", "pixelate", "jpeg_compression"]
EXTRA = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]
# frequency families following Yin et al. (2019)
FAMILY = {"gaussian_noise": "noise", "shot_noise": "noise", "impulse_noise": "noise",
          "speckle_noise": "noise", "defocus_blur": "blur", "glass_blur": "blur",
          "motion_blur": "blur", "zoom_blur": "blur", "gaussian_blur": "blur",
          "snow": "weather", "frost": "weather", "fog": "weather", "spatter": "weather",
          "brightness": "digital", "contrast": "digital", "elastic_transform": "digital",
          "pixelate": "digital", "jpeg_compression": "digital", "saturate": "digital"}


def cifar10(split):
    if split == "train":
        x, y = np.load(CACHE / "train-images.npy"), np.load(CACHE / "train-labels.npy")
    elif split == "test":
        x, y = np.load(CACHE / "test-images.npy"), np.load(CACHE / "test-labels.npy")
    elif split == "cifar10.1":
        x = np.load(CACHE / "cifar10.1_v6_data.npy").transpose(0, 3, 1, 2)
        y = np.load(CACHE / "cifar10.1_v6_labels.npy")
    elif split == "cifar10.2":
        x, y = np.load(CACHE / "cifar102-images.npy"), np.load(CACHE / "cifar102-labels.npy")
    else:
        raise KeyError(split)
    return np.ascontiguousarray(x), y.astype(np.int64)


def cifar10c(corruption, severity, idx=None):
    """Returns uint8 (N,3,32,32) and labels for given severity (1..5)."""
    arr = np.load(C10C / f"{corruption}.npy", mmap_mode="r")
    lab = np.load(C10C / "labels.npy", mmap_mode="r")
    sl = slice((severity - 1) * 10000, severity * 10000)
    x, y = arr[sl], lab[sl]
    if idx is not None:
        x, y = x[idx], y[idx]
    return np.ascontiguousarray(np.asarray(x).transpose(0, 3, 1, 2)), np.asarray(y).astype(np.int64)


def to_float(x_uint8, device):
    return torch.as_tensor(x_uint8, device=device).float().div_(255.0)


def gpu_crop_flip(x, pad=4, generator=None):
    """Random crop with reflection padding and horizontal flip, per sample (x float B,C,H,W)."""
    B, C, H, W = x.shape
    xp = torch.nn.functional.pad(x, (pad, pad, pad, pad), mode="reflect")
    dx = torch.randint(0, 2 * pad + 1, (B,), device=x.device, generator=generator)
    dy = torch.randint(0, 2 * pad + 1, (B,), device=x.device, generator=generator)
    rows = dy[:, None] + torch.arange(H, device=x.device)[None]
    cols = dx[:, None] + torch.arange(W, device=x.device)[None]
    out = xp.gather(2, rows[:, None, :, None].expand(B, C, H, W + 2 * pad))
    out = out.gather(3, cols[:, None, None, :].expand(B, C, H, W))
    flip = torch.rand(B, device=x.device, generator=generator) < 0.5
    out = torch.where(flip.view(B, 1, 1, 1), out.flip(-1), out)
    return out
