"""Evaluate trained CIFAR models: accuracy suites + interventional / gradient lens.

python code/eval_cifar.py NAME [NAME ...]      (NAME = checkpoint stem in .runtime/ckpt)
Writes results/cifar/NAME.json and .runtime/eval/NAME.npz
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from data import cifar10, cifar10c, CORRUPTIONS, EXTRA, C10C, ROOT
from models import make_model
from scale import make_bands, degrade, lens, grad_lens, normalize, lens_stats

DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
if DEV == "cuda":
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
OUT = ROOT / "results" / "cifar"
NPZ = ROOT / ".runtime" / "eval"
S = 4

rng = np.random.RandomState(12345)
C_IDX = np.sort(rng.choice(10000, 2000, replace=False))      # CIFAR-10-C subset
L_IDX = np.sort(rng.choice(10000, 1000, replace=False))      # lens subset
PERMS = [np.random.RandomState(7 + k).permutation(1000) for k in range(2)]

CONDITIONS = {"clean": []}
for b in range(S):
    CONDITIONS[f"kill{b}"] = [b]
CONDITIONS["finecut"] = [0, 1]
CONDITIONS["coarsecut"] = [2, 3]
for b in range(S):
    CONDITIONS[f"keep{b}"] = [c for c in range(S) if c != b]
NAT = [("gaussian_noise", 3), ("gaussian_noise", 5), ("defocus_blur", 3), ("defocus_blur", 5),
       ("contrast", 3), ("contrast", 5), ("fog", 3), ("fog", 5)]


def load(name):
    ck = torch.load(ROOT / ".runtime" / "ckpt" / f"{name}.pt", map_location="cpu", weights_only=False)
    m = make_model(ck["args"]["arch"])
    m.load_state_dict(ck["model"])
    return m.to(DEV).eval(), ck


@torch.no_grad()
def accuracy(model, x_uint8, y, bs=1000):
    c = 0
    for i in range(0, len(y), bs):
        xb = torch.as_tensor(x_uint8[i:i + bs], device=DEV).float() / 255
        c += (model(xb).argmax(-1).cpu().numpy() == y[i:i + bs]).sum()
    return float(c / len(y))


_cache = {}


def condition_inputs(dec_cpu, cond, x):
    if cond not in _cache:
        g = torch.Generator().manual_seed(100 + list(CONDITIONS).index(cond))
        _cache[cond] = degrade(dec_cpu, x, CONDITIONS[cond], 1.0, "noise", g) if CONDITIONS[cond] else x
    return _cache[cond]


def lens_block(model, dec, xc, yc):
    donors = [xc[torch.as_tensor(p)] for p in PERMS]
    L = lens(model, dec, xc, donors, y=yc)
    G = grad_lens(model, dec, xc, y=yc)
    p_int = normalize(L["tv"])
    p_grad = normalize(G)
    mu_i, H_i = lens_stats(p_int)
    mu_g, H_g = lens_stats(p_grad)
    pred = L["p0"].argmax(-1)
    return {"tv": L["tv"].cpu().numpy(), "flip": L["flip"].cpu().numpy(), "dloss": L["dloss"].cpu().numpy(),
            "grad": G.cpu().numpy(), "p_int": p_int.cpu().numpy(), "p_grad": p_grad.cpu().numpy(),
            "mu_int": mu_i.cpu().numpy(), "mu_grad": mu_g.cpu().numpy(), "H_int": H_i.cpu().numpy(),
            "H_grad": H_g.cpu().numpy(), "correct": (pred == yc).float().cpu().numpy()}


def evaluate(name):
    model, ck = load(name)
    res = {"name": name, "args": ck["args"], "train_log": ck["log"]}
    # ---------------- accuracy suites
    for split in ["test", "cifar10.1", "cifar10.2"]:
        x, y = cifar10(split)
        res[f"acc_{split}"] = accuracy(model, x, y)
    if (C10C / "labels.npy").exists():
        res["c10c"] = {}
        for c in CORRUPTIONS + EXTRA:
            if not (C10C / f"{c}.npy").exists():
                continue
            res["c10c"][c] = [accuracy(model, *cifar10c(c, s, C_IDX)) for s in range(1, 6)]
    # ---------------- controlled lens
    dec_cpu = make_bands("fft", 32, S, "cpu")
    dec = make_bands("fft", 32, S, DEV)
    xte, yte = cifar10("test")
    x = torch.as_tensor(xte[L_IDX]).float() / 255
    y = torch.as_tensor(yte[L_IDX], device=DEV)
    per = {}
    res["lens"] = {}
    for cond in CONDITIONS:
        xc = condition_inputs(dec_cpu, cond, x).to(DEV)
        blk = lens_block(model, dec, xc, y)
        per[cond] = blk
        kill = CONDITIONS[cond]
        summ = {"acc": float(blk["correct"].mean()),
                "p_int": blk["p_int"].mean(0).tolist(), "p_grad": blk["p_grad"].mean(0).tolist(),
                "tv": blk["tv"].mean(0).tolist(), "flip": blk["flip"].mean(0).tolist(),
                "mu_int": float(blk["mu_int"].mean()), "mu_grad": float(blk["mu_grad"].mean()),
                "H_int": float(blk["H_int"].mean()), "H_grad": float(blk["H_grad"].mean()),
                "Z_int": float(blk["mu_int"].var()), "Z_grad": float(blk["mu_grad"].var())}
        if kill:
            summ["M_int"] = float(blk["p_int"][:, kill].sum(1).mean())
            summ["M_grad"] = float(blk["p_grad"][:, kill].sum(1).mean())
            summ["distract_flip"] = float(blk["flip"][:, kill].max(1).mean())
            summ["distract_tv"] = float(blk["tv"][:, kill].sum(1).mean())
        res["lens"][cond] = summ
    # tracking gain from keep-b conditions (s* = b+1)
    for kind in ["int", "grad"]:
        mus = np.concatenate([per[f"keep{b}"][f"mu_{kind}"] for b in range(S)])
        sst = np.concatenate([np.full(1000, b + 1.0) for b in range(S)])
        kappa = np.cov(mus, sst)[0, 1] / np.var(sst, ddof=1)
        F = np.mean(np.abs(mus - sst))
        res[f"kappa_{kind}"] = float(kappa)
        res[f"F_{kind}"] = float(F)
    # elasticity per killed band
    for kind in ["int", "grad"]:
        e = []
        for b in range(S):
            pc = res["lens"]["clean"][f"p_{kind}"][b]
            pk = res["lens"][f"kill{b}"][f"p_{kind}"][b]
            e.append(1 - pk / max(pc, 1e-9))
        res[f"elasticity_{kind}"] = e
    # ---------------- natural-corruption lens
    if (C10C / "labels.npy").exists():
        res["nat_lens"] = {}
        for c, s in NAT:
            if not (C10C / f"{c}.npy").exists():
                continue
            xc_u8, yc = cifar10c(c, s, L_IDX)
            xc = torch.as_tensor(xc_u8, device=DEV).float() / 255
            blk = lens_block(model, dec, xc, torch.as_tensor(yc, device=DEV))
            per[f"{c}-{s}"] = blk
            res["nat_lens"][f"{c}-{s}"] = {"acc": float(blk["correct"].mean()),
                                           "p_int": blk["p_int"].mean(0).tolist(),
                                           "p_grad": blk["p_grad"].mean(0).tolist(),
                                           "mu_int": float(blk["mu_int"].mean()),
                                           "mu_grad": float(blk["mu_grad"].mean()),
                                           "tv": blk["tv"].mean(0).tolist()}
    OUT.mkdir(parents=True, exist_ok=True)
    NPZ.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f"{name}.json", "w"), indent=1)
    np.savez_compressed(NPZ / f"{name}.npz", **{f"{k}__{f}": v for k, d in per.items() for f, v in d.items()})
    print(name, "clean", res["acc_test"], "kappa_int", round(res["kappa_int"], 3),
          "kappa_grad", round(res["kappa_grad"], 3), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        evaluate(n)
