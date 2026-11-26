"""Pre-decode ImageNet-20 (Imagenette + ImageWoof) train & val JPEGs once into /dev/shm/imnet20_cache/
with atomic completion marker READY so running/upcoming train_imnet20.py subprocesses eliminate JPEG
decode overhead without interrupting active GPU jobs."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import torchvision.transforms.v2 as T

from train_imnet20 import build_file_list

SHM = Path("/dev/shm/imnet20_cache")


def _dec_train(path_y):
    path, y = path_y
    with Image.open(path) as im:
        im = im.convert("RGB").resize((256, 256), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8), y


def _dec_val(path_y):
    path, y = path_y
    geo = T.Compose([T.Resize(256), T.CenterCrop(224)])
    with Image.open(path) as im:
        im = geo(im.convert("RGB"))
        return np.asarray(im, dtype=np.uint8), y


def main():
    if (SHM / "READY").exists():
        print("SHM cache already READY")
        return
    SHM.mkdir(parents=True, exist_ok=True)
    tr_items, _ = build_file_list("train")
    va_items, _ = build_file_list("val")
    print(f"Decoding train={len(tr_items)} val={len(va_items)} into {SHM} ...", flush=True)

    with ThreadPoolExecutor(max_workers=24) as ex:
        tr_res = list(ex.map(_dec_train, tr_items))
        va_res = list(ex.map(_dec_val, va_items))

    tr_x = np.stack([x for x, _ in tr_res], axis=0)
    tr_y = np.asarray([y for _, y in tr_res], dtype=np.int64)
    va_x = np.stack([x for x, _ in va_res], axis=0)
    va_y = np.asarray([y for _, y in va_res], dtype=np.int64)

    np.save(SHM / "train_256.npy", tr_x)
    np.save(SHM / "train_y.npy", tr_y)
    np.save(SHM / "val_224.npy", va_x)
    np.save(SHM / "val_y.npy", va_y)
    (SHM / "READY").write_text("ok\n")
    print(f"READY: train={tr_x.shape} val={va_x.shape}", flush=True)


if __name__ == "__main__":
    main()
