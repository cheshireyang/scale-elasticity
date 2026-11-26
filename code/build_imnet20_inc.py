"""Pre-generate official Hendrycks 15-corruption ImageNet-C evaluation arrays (severities 1..5)
on the stratified 400-image (20/class x 20 classes) 224x224 ImageNet-20 validation subset using
the official `imagecorruptions` package in parallel across CPU workers.

Writes deterministic uint8 arrays (N, 3, 224, 224) and labels.npy to:
  .runtime/data/imnet20_inc15/
so every model trained in train_imnet20.py evaluates on identical, standard Hendrycks ImageNet-C
corruptions in ~1.5 seconds on GPU.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
if not hasattr(np, "float_"):
    np.float_ = np.float64  # NumPy 2.x compatibility for imagecorruptions.fog
from PIL import Image
import skimage.filters as _sf
import torchvision.transforms.v2 as T
import imagecorruptions.corruptions as _ic
from imagecorruptions import corrupt

_orig_gaussian = _sf.gaussian


def _compat_gaussian(image, sigma=1, output=None, mode="nearest", cval=0,
                     multichannel=None, preserve_range=False, truncate=4.0, **kw):
    ch = -1 if multichannel else None
    return _orig_gaussian(image, sigma=sigma, mode=mode, cval=cval,
                          channel_axis=ch, preserve_range=preserve_range, truncate=truncate, **kw)


_ic.gaussian = _compat_gaussian

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / ".runtime" / "data" / "imnet20"
OUT_DIR = ROOT / ".runtime" / "data" / "imnet20_inc15"

OFFICIAL_15 = [
    ("gaussian_noise", "noise"), ("shot_noise", "noise"), ("impulse_noise", "noise"),
    ("defocus_blur", "blur"), ("glass_blur", "blur"), ("motion_blur", "blur"), ("zoom_blur", "blur"),
    ("snow", "weather"), ("frost", "weather"), ("fog", "weather"), ("brightness", "weather"),
    ("contrast", "digital"), ("elastic_transform", "digital"), ("pixelate", "digital"), ("jpeg_compression", "digital"),
]


def build_val_subset(per_class: int = 20):
    class_dirs = []
    for sub in ("imagenette2-320", "imagewoof2-320"):
        root = DATA_DIR / sub / "val"
        if root.exists():
            for d in sorted(root.iterdir()):
                if d.is_dir():
                    class_dirs.append(d)
    classes = sorted({d.name for d in class_dirs})
    c2i = {c: i for i, c in enumerate(classes)}
    by_cls = {i: [] for i in range(len(classes))}
    for d in class_dirs:
        y = c2i[d.name]
        for p in sorted(d.glob("*")):
            if p.suffix.lower() in (".jpeg", ".jpg", ".png"):
                by_cls[y].append(str(p))

    geo = T.Compose([T.Resize(256), T.CenterCrop(224)])
    rng = np.random.RandomState(2026)
    imgs, labels = [], []
    for y in range(len(classes)):
        paths = by_cls[y]
        chosen = sorted(rng.choice(len(paths), min(per_class, len(paths)), replace=False))
        for idx in chosen:
            with Image.open(paths[idx]) as im:
                im = geo(im.convert("RGB"))
                imgs.append(np.asarray(im, dtype=np.uint8))  # (224, 224, 3)
                labels.append(y)
    return np.stack(imgs, axis=0), np.asarray(labels, dtype=np.int64)


def _gen_one(task):
    cname, sev, clean_hwc = task
    out_path = OUT_DIR / f"{cname}_s{sev}.npy"
    if out_path.exists():
        return f"skip {cname} s{sev}"
    np.random.seed(1000 + sev * 37 + sum(ord(ch) for ch in cname))
    n = len(clean_hwc)
    arr = np.empty((n, 3, 224, 224), dtype=np.uint8)
    for i in range(n):
        c_im = corrupt(clean_hwc[i], corruption_name=cname, severity=sev)
        arr[i] = np.asarray(c_im, dtype=np.uint8).transpose(2, 0, 1)
    np.save(out_path, arr)
    return f"done {cname} s{sev}"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clean_hwc, labels = build_val_subset(per_class=20)
    np.save(OUT_DIR / "clean.npy", clean_hwc.transpose(0, 3, 1, 2))
    np.save(OUT_DIR / "labels.npy", labels)
    print(f"Saved clean ({len(labels)} images, 20 classes) to {OUT_DIR}", flush=True)

    tasks = [(cname, sev, clean_hwc) for cname, _ in OFFICIAL_15 for sev in (1, 2, 3, 4, 5)]
    with ProcessPoolExecutor(max_workers=24) as ex:
        for i, msg in enumerate(ex.map(_gen_one, tasks), 1):
            if i % 10 == 0 or i == len(tasks):
                print(f"[{i}/{len(tasks)}] {msg}", flush=True)


if __name__ == "__main__":
    main()
