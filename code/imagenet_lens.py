"""Interventional scale lens and elasticity of pretrained ImageNet classifiers.

python code/imagenet_lens.py --cohort r50|timm [--models a,b,c] [--n 256]
Writes results/imagenet/<cohort>/<model>.json
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from scale import make_bands, degrade, lens, grad_lens, normalize, lens_stats

ROOT = Path(__file__).resolve().parents[1]
INP = ROOT / ".runtime" / "inputs"
OUT = ROOT / "results" / "imagenet"
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
S = 6

CUE_IDX = {
    "airplane": [404], "bear": [294, 295, 296, 297], "bicycle": [444, 671],
    "bird": [8, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 22, 23, 24, 80, 81, 82, 83, 87, 88, 89, 90,
             91, 92, 93, 94, 95, 96, 98, 99, 100, 127, 128, 129, 130, 131, 132, 133, 135, 136, 137,
             138, 139, 140, 141, 142, 143, 144, 145],
    "boat": [472, 554, 625, 814, 914], "bottle": [440, 720, 737, 898, 899, 901, 907],
    "car": [436, 511, 817], "cat": [281, 282, 283, 284, 285, 286], "chair": [423, 559, 765, 857],
    "clock": [409, 530, 892],
    "dog": list(range(152, 192)) + [193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203] +
           list(range(205, 227)) + [228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241,
                                    243, 244, 245, 246, 247, 248, 249, 250, 252, 253, 254, 255, 256, 257,
                                    259, 261, 262, 263, 265, 266, 267, 268],
    "elephant": [385, 386], "keyboard": [508, 878], "knife": [499], "oven": [766],
    "truck": [555, 569, 656, 675, 717, 734, 864, 867],
}
CUE_CATS = sorted(CUE_IDX)

CONDITIONS = {"clean": []}
for b in range(S):
    CONDITIONS[f"kill{b}"] = [b]
CONDITIONS["finecut"] = [0, 1, 2]
CONDITIONS["coarsecut"] = [3, 4, 5]
INC = ["gaussian_noise", "defocus_blur", "contrast", "fog"]


class Wrapped(nn.Module):
    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def load_model(cohort, name):
    import timm
    if cohort == "r50":
        import r50_zoo
        net, mean, std = r50_zoo.load(name)
    else:
        local = ROOT / ".runtime" / "models" / "timm" / name / "model.safetensors"
        if local.exists():
            net = timm.create_model(name, pretrained=True, pretrained_cfg_overlay={"file": str(local)})
        else:
            net = timm.create_model(name, pretrained=True)
        cfg = net.pretrained_cfg
        mean, std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
    return Wrapped(net.eval(), mean, std).to(DEV).eval()


def load_inputs(n):
    z = np.load(INP / "v2.npz")
    rng = np.random.RandomState(2026)
    idx = np.sort(rng.choice(len(z["labels"]), n, replace=False))
    x = torch.as_tensor(z["pixels"][idx]).float() / 255
    y = torch.as_tensor(z["labels"][idx])
    return x, y


@torch.no_grad()
def predict(model, x, bs=64):
    out = []
    for i in range(0, len(x), bs):
        out.append(torch.softmax(model(x[i:i + bs].to(DEV)).float(), -1).cpu())
    return torch.cat(out)


def shape_bias(model):
    z = np.load(INP / "cue.npz")
    x = torch.as_tensor(z["pixels"]).float() / 255
    shape, texture = z["labels"], z["split"]
    p = predict(model, x)
    agg = torch.stack([p[:, CUE_IDX[c]].mean(1) for c in CUE_CATS], 1)
    pred = np.array(CUE_CATS)[agg.argmax(1).numpy()]
    keep = shape != texture
    s_hit = (pred == shape) & keep
    t_hit = (pred == texture) & keep
    return float(s_hit.sum() / max(s_hit.sum() + t_hit.sum(), 1)), float(s_hit.sum() / keep.sum())


def lens_summary(model, dec, xc, y, kill, with_grad, return_p0=False):
    xd = xc.to(DEV)
    donors = [xd[torch.as_tensor(np.random.RandomState(11).permutation(len(xd)))]]
    yy = y.to(DEV)
    L = {k: [] for k in ("tv", "flip", "dloss", "p0")}
    for i in range(0, len(xd), 64):
        Li = lens(model, dec, xd[i:i + 64], [d[i:i + 64] for d in donors], y=yy[i:i + 64], bs=64)
        for k in L:
            L[k].append(Li[k])
    L = {k: torch.cat(v) for k, v in L.items()}
    p_int = normalize(L["tv"])
    mu, H = lens_stats(p_int)
    acc = float((L["p0"].argmax(-1) == yy).float().mean())
    out = {"acc": acc, "p_int": p_int.mean(0).tolist(), "tv": L["tv"].mean(0).tolist(),
           "flip": L["flip"].mean(0).tolist(), "dloss": L["dloss"].mean(0).tolist(),
           "mu_int": float(mu.mean()), "Z_int": float(mu.var()), "H_int": float(H.mean()),
           "mu_int_samples": mu.cpu().numpy().round(4).tolist()}
    if kill:
        out["M_int"] = float(p_int[:, kill].sum(1).mean())
        out["distract_flip"] = float(L["flip"][:, kill].max(1).values.mean())
        out["distract_tv"] = float(L["tv"][:, kill].sum(1).mean())
    if with_grad:
        G = grad_lens(model, dec, xd, y=yy, bs=32)
        pg = normalize(G)
        mug, _ = lens_stats(pg)
        out["p_grad"] = pg.mean(0).tolist()
        out["mu_grad"] = float(mug.mean())
        out["Z_grad"] = float(mug.var())
        if kill:
            out["M_grad"] = float(pg[:, kill].sum(1).mean())
    return (out, L["p0"].cpu()) if return_p0 else out


def _js_consistency(p, q):
    m = 0.5 * (p + q)
    kl1 = (p * (torch.log(p.clamp_min(1e-12)) - torch.log(m.clamp_min(1e-12)))).sum(-1)
    kl2 = (q * (torch.log(q.clamp_min(1e-12)) - torch.log(m.clamp_min(1e-12)))).sum(-1)
    js = 0.5 * (kl1 + kl2) / np.log(2.0)
    return float((1.0 - js).mean()), float((p.argmax(-1) == q.argmax(-1)).float().mean())


def run(cohort, name, n, basis="fft", out_subdir=""):
    t0 = time.time()
    model = load_model(cohort, name)
    dec_cpu = make_bands(basis, 224, S, "cpu")
    dec = make_bands(basis, 224, S, DEV)
    x, y = load_inputs(n)
    res = {"model": name, "cohort": cohort, "basis": basis, "n": n, "lens": {}}
    p0_cache = {}
    for ci, (cond, kill) in enumerate(CONDITIONS.items()):
        g = torch.Generator().manual_seed(500 + ci)
        xc = degrade(dec_cpu, x, kill, 1.0, "noise", g) if kill else x
        want_p0 = cond in ("finecut", "coarsecut")
        ret = lens_summary(model, dec, xc, y, kill,
                           with_grad=cond in ("clean", "finecut", "coarsecut"),
                           return_p0=want_p0)
        if want_p0:
            res["lens"][cond], p0_cache[cond] = ret
        else:
            res["lens"][cond] = ret
    res["C_consistency"], res["agree_fine_coarse"] = _js_consistency(p0_cache["finecut"], p0_cache["coarsecut"])
    # elasticity: share of reliance that left the destroyed bands relative to a rigid lens
    pc = np.array(res["lens"]["clean"]["p_int"])
    el = {}
    for cond, kill in CONDITIONS.items():
        if kill:
            rigid = pc[kill].sum()
            el[cond] = 1 - res["lens"][cond]["M_int"] / max(rigid, 1e-9)
    res["elasticity"] = el
    # ImageNet-C subsets (severity 5)
    res["inc"] = {}
    for c in INC:
        z = np.load(INP / f"{c}.npz")
        xc = torch.as_tensor(z["pixels"]).float() / 255
        yc = torch.as_tensor(z["labels"])
        p = predict(model, xc)
        res["inc"][c] = float((p.argmax(1) == yc).float().mean())
    res["shape_bias"], res["cue_shape_acc"] = shape_bias(model)
    res["seconds"] = time.time() - t0
    sub = out_subdir if out_subdir else (cohort if basis == "fft" else f"{cohort}_{basis}")
    d = OUT / sub
    d.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(d / f"{name}.json", "w"))
    print(name, f"{res['seconds']:.0f}s", "acc", round(res["lens"]["clean"]["acc"], 3),
          "E_fine", round(el["finecut"], 3), "E_coarse", round(el["coarsecut"], 3),
          "C", round(res["C_consistency"], 3), "shape", round(res["shape_bias"], 3), flush=True)
    del model
    import gc
    gc.collect()
    if DEV == "mps":
        torch.mps.empty_cache()
    elif DEV == "cuda":
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="timm")
    ap.add_argument("--basis", default="fft", choices=["fft", "haar"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--models", default="")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--out_subdir", default="")
    ap.add_argument("--skip_existing", action="store_true")
    a = ap.parse_args()
    global DEV
    if a.device != "auto":
        DEV = a.device
    names = [m for m in a.models.split(",") if m]
    sub = a.out_subdir if a.out_subdir else (a.cohort if a.basis == "fft" else f"{a.cohort}_{a.basis}")
    for nm in names:
        if a.skip_existing and (OUT / sub / f"{nm}.json").exists():
            continue
        try:
            run(a.cohort, nm, a.n, basis=a.basis, out_subdir=a.out_subdir)
        except Exception as e:  # keep going; report failures
            print("FAIL", nm, repr(e)[:300], flush=True)


if __name__ == "__main__":
    main()
