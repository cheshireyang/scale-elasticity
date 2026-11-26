"""Extra CIFAR-10 evaluations for trained checkpoints:
1. Haar wavelet cross-basis lens (basis invariance check against FFT).
2. Local-global consistency C = 1 - JS(f(x_fine) || f(x_coarse)) / log(2).
3. Continuous deformation / elasticity curve across noise amplitude gamma in [0..2.0]
   plus exact restoration check.

Usage:
  python code/eval_cifar_extra.py NAME [NAME ...]
Writes results/cifar_extra/NAME.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import cifar10, ROOT
from models import make_model
from scale import make_bands, degrade, lens, grad_lens, normalize, lens_stats

DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
OUT = ROOT / "results" / "cifar_extra"
S = 4

rng = np.random.RandomState(12345)
L_IDX = np.sort(rng.choice(10000, 1000, replace=False))
PERMS = [np.random.RandomState(7 + k).permutation(1000) for k in range(2)]
GAMMAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def load(name):
    ck = torch.load(ROOT / ".runtime" / "ckpt" / f"{name}.pt", map_location="cpu", weights_only=False)
    m = make_model(ck["args"]["arch"])
    m.load_state_dict(ck["model"])
    return m.to(DEV).eval(), ck


@torch.no_grad()
def probs(model, x, bs=256):
    out = []
    for i in range(0, len(x), bs):
        out.append(F.softmax(model(x[i:i + bs]).float(), -1))
    return torch.cat(out)


def js_div(p, q):
    m = 0.5 * (p + q)
    kl1 = (p * (torch.log(p.clamp_min(1e-12)) - torch.log(m.clamp_min(1e-12)))).sum(-1)
    kl2 = (q * (torch.log(q.clamp_min(1e-12)) - torch.log(m.clamp_min(1e-12)))).sum(-1)
    return 0.5 * (kl1 + kl2)


def eval_extra(name):
    model, ck = load(name)
    xte, yte = cifar10("test")
    x_cpu = torch.as_tensor(xte[L_IDX]).float() / 255
    x_dev = x_cpu.to(DEV)
    y_dev = torch.as_tensor(yte[L_IDX], device=DEV)

    res = {"name": name, "args": ck["args"]}

    # 1. Cross-basis lens (FFT vs Haar) + Local-Global Consistency C
    for basis in ("fft", "haar"):
        dec_cpu = make_bands(basis, 32, S, "cpu")
        dec = make_bands(basis, 32, S, DEV)
        conds = {"clean": [], "finecut": [0, 1], "coarsecut": [2, 3],
                 "keep0": [1, 2, 3], "keep1": [0, 2, 3], "keep2": [0, 1, 3], "keep3": [0, 1, 2]}
        out_b = {}
        mus_i, mus_g, ssts = [], [], []
        p_fine_only, p_coarse_only = None, None
        for ci, (cname, kill) in enumerate(conds.items()):
            g = torch.Generator().manual_seed(300 + ci)
            xc = (degrade(dec_cpu, x_cpu, kill, 1.0, "noise", g) if kill else x_cpu).to(DEV)
            donors = [xc[torch.as_tensor(p, device=DEV)] for p in PERMS]
            L = lens(model, dec, xc, donors, y=y_dev)
            G = grad_lens(model, dec, xc, y=y_dev)
            pi = normalize(L["tv"])
            pg = normalize(G)
            mi, Hi = lens_stats(pi)
            mg, Hg = lens_stats(pg)
            acc = float((L["p0"].argmax(-1) == y_dev).float().mean())
            entry = {
                "acc": acc,
                "p_int": pi.mean(0).cpu().tolist(),
                "p_grad": pg.mean(0).cpu().tolist(),
                "mu_int": float(mi.mean()),
                "mu_grad": float(mg.mean()),
                "H_int": float(Hi.mean()),
                "Z_int": float(mi.var()),
            }
            if kill:
                entry["M_int"] = float(pi[:, kill].sum(1).mean())
                entry["M_grad"] = float(pg[:, kill].sum(1).mean())
                entry["distract_flip"] = float(L["flip"][:, kill].max(1).values.mean())
            out_b[cname] = entry
            if cname == "coarsecut":
                p_fine_only = L["p0"]
            elif cname == "finecut":
                p_coarse_only = L["p0"]
            if cname.startswith("keep"):
                b = int(cname[4:])
                mus_i.append(mi.cpu().numpy())
                mus_g.append(mg.cpu().numpy())
                ssts.append(np.full(len(x_cpu), b + 1.0))

        mus_i, mus_g, ssts = np.concatenate(mus_i), np.concatenate(mus_g), np.concatenate(ssts)
        pc_i = np.array(out_b["clean"]["p_int"])
        pc_g = np.array(out_b["clean"]["p_grad"])
        js_fg = js_div(p_fine_only, p_coarse_only) / math.log(2.0)  # normalized in [0, 1]
        C_cons = float((1.0 - js_fg).mean())
        out_b["summary"] = {
            "kappa_int": float(np.cov(mus_i, ssts)[0, 1] / np.var(ssts, ddof=1)),
            "kappa_grad": float(np.cov(mus_g, ssts)[0, 1] / np.var(ssts, ddof=1)),
            "F_int": float(np.mean(np.abs(mus_i - ssts))),
            "F_grad": float(np.mean(np.abs(mus_g - ssts))),
            "E_fine_int": float(1.0 - out_b["finecut"]["M_int"] / max(pc_i[:2].sum(), 1e-9)),
            "E_coarse_int": float(1.0 - out_b["coarsecut"]["M_int"] / max(pc_i[2:].sum(), 1e-9)),
            "E_fine_grad": float(1.0 - out_b["finecut"]["M_grad"] / max(pc_g[:2].sum(), 1e-9)),
            "E_coarse_grad": float(1.0 - out_b["coarsecut"]["M_grad"] / max(pc_g[2:].sum(), 1e-9)),
            "C_consistency": C_cons,
            "agree_fine_coarse": float((p_fine_only.argmax(-1) == p_coarse_only.argmax(-1)).float().mean()),
        }
        res[basis] = out_b

    # 2. Continuous elasticity deformation curve (FFT, finecut & coarsecut across gamma)
    dec_cpu = make_bands("fft", 32, S, "cpu")
    dec = make_bands("fft", 32, S, DEV)
    curve = {"gammas": GAMMAS, "finecut": [], "coarsecut": []}
    for cname, kill in [("finecut", [0, 1]), ("coarsecut", [2, 3])]:
        for gi, gam in enumerate(GAMMAS):
            if gam == 0.0:
                xc = x_dev
            else:
                g = torch.Generator().manual_seed(700 + gi)
                xc = degrade(dec_cpu, x_cpu, kill, gam, "noise", g).to(DEV)
            donors = [xc[torch.as_tensor(PERMS[0], device=DEV)]]
            L = lens(model, dec, xc, donors, y=y_dev)
            pi = normalize(L["tv"])
            mi, _ = lens_stats(pi)
            curve[cname].append({
                "gamma": gam,
                "acc": float((L["p0"].argmax(-1) == y_dev).float().mean()),
                "mu_int": float(mi.mean()),
                "M_int": float(pi[:, kill].sum(1).mean()),
                "distract_flip": float(L["flip"][:, kill].max(1).values.mean()),
            })
    res["curve"] = curve

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f"{name}.json", "w"), indent=1)
    sf, sh = res["fft"]["summary"], res["haar"]["summary"]
    print(f"[extra] {name:24s} | FFT: kap={sf['kappa_int']:.3f} Ef={sf['E_fine_int']:.3f} Ec={sf['E_coarse_int']:.3f} C={sf['C_consistency']:.3f} "
          f"| Haar: kap={sh['kappa_int']:.3f} Ef={sh['E_fine_int']:.3f} Ec={sh['E_coarse_int']:.3f} C={sh['C_consistency']:.3f}", flush=True)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        eval_extra(nm)
