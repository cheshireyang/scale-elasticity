"""Pillar 1: Controlled Multi-Scale Discovery Benchmark (ScaleShortcut-4).

Constructs 32x32 RGB 4-class images decomposed into S=4 orthogonal radial FFT octave
bands (s=1 finest/local ... s=4 coarsest/global). Every class has a distinct, learnable
structured pattern in every band; all bands are energy-normalized per sample so band
L2 energy never reveals which band carries the signal.

Two controlled tasks across CNN, ViT, MLP-Mixer, and SSM:
  Task 1A ('shortcut'): Per-sample ground-truth informative band s*(x) ~ Uniform{2,3,4}
      carries true label y; band 1 (finest) carries a correlated shortcut label y_sc
      (P(y_sc = y) = 0.95 during training); remaining bands carry energy-matched noise.
      Test splits:
        - id       : same 95% shortcut correlation
        - clean    : band 1 replaced by energy-matched noise (only s*(x) informative)
        - conflict : band 1 carries a conflicting wrong class y_sc != y
  Task 1B ('redundant'): Direct empirical realization of Theorem 1. During training,
      all S=4 bands redundantly carry true label y. At test time, only a single band
      s*(x) in {1,2,3,4} survives (keep0..keep3) or half-spectrum cuts (finecut/coarsecut)
      destroy fine or coarse bands.

Training regimes: erm, gradfocus, band, set.
Writes results/pillar1/<task>_<arch>_<regime>_s<seed>.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import ResNet, ViT, Mixer, SSM
from scale import make_bands, lens, grad_lens, normalize, lens_stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "pillar1"
S = 4
N_CLASSES = 4


# ----------------------------------------------------------------------------------------
# Structured per-band pattern generators (all projected into their exact orthogonal band)
# ----------------------------------------------------------------------------------------
def _unit_rms(x: torch.Tensor) -> torch.Tensor:
    rms = x.pow(2).mean(dim=(-3, -2, -1), keepdim=True).sqrt().clamp_min(1e-8)
    return x / rms


def generate_band_patterns(dec, y: torch.Tensor, b: int, gen: torch.Generator) -> torch.Tensor:
    """Generate structured 32x32 RGB patterns for class y in {0,1,2,3} strictly in band b.
    All patterns are projected onto band b and unit-RMS normalized.
    """
    dev = y.device
    B = len(y)
    H = W = dec.size
    yy = torch.linspace(-1.0, 1.0, H, device=dev).view(1, 1, H, 1)
    xx = torch.linspace(-1.0, 1.0, W, device=dev).view(1, 1, 1, W)

    # Per-sample random phase / jitter / color weight (class-independent nuisance variation)
    phi = torch.rand(B, 1, 1, 1, device=dev, generator=gen) * 2 * math.pi
    col = 0.5 + 0.5 * torch.rand(B, 3, 1, 1, device=dev, generator=gen)
    sign_c = torch.where(torch.rand(B, 3, 1, 1, device=dev, generator=gen) < 0.5, 1.0, -1.0)
    col = col * sign_c

    if b == 0:
        # Band 1 (finest, rho >= 0.25): high-frequency oriented grating (4 angles)
        angles = torch.tensor([0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4], device=dev)[y]
        ca = torch.cos(angles).view(B, 1, 1, 1)
        sa = torch.sin(angles).view(B, 1, 1, 1)
        freq = (0.31 + 0.08 * torch.rand(B, 1, 1, 1, device=dev, generator=gen)) * H * math.pi
        coord = ca * xx + sa * yy
        pat = torch.cos(freq * coord + phi)
        # Mild spatial envelope so it is spatially rich
        raw = pat * col
    elif b == 1:
        # Band 2 (mid-fine, rho in [0.125, 0.25)): 4 mid-frequency oriented gratings
        angles = torch.tensor([0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4], device=dev)[y]
        ca = torch.cos(angles).view(B, 1, 1, 1)
        sa = torch.sin(angles).view(B, 1, 1, 1)
        freq = (0.155 + 0.055 * torch.rand(B, 1, 1, 1, device=dev, generator=gen)) * H * math.pi
        coord = ca * xx + sa * yy
        raw = torch.cos(freq * coord + phi) * col
    elif b == 2:
        # Band 3 (mid-coarse, rho in [0.0625, 0.125)): 4 distinct mid-scale shapes / motifs
        # with random translation jitter
        dx = (torch.rand(B, 1, 1, 1, device=dev, generator=gen) - 0.5) * 0.35
        dy = (torch.rand(B, 1, 1, 1, device=dev, generator=gen) - 0.5) * 0.35
        xr = xx - dx
        yr = yy - dy
        r = torch.sqrt(xr ** 2 + yr ** 2)
        c0 = torch.exp(-((r - 0.36) ** 2) / (2 * 0.09 ** 2))  # ring
        c1 = ((xr.abs() < 0.38) & (yr.abs() < 0.38)).float() - 0.5 * ((xr.abs() < 0.18) & (yr.abs() < 0.18)).float()  # hollow box
        c2 = ((xr.abs() < 0.13) | (yr.abs() < 0.13)).float() * (r < 0.55).float()  # cross
        c3 = ((xr.abs() + yr.abs()) < 0.48).float()  # diamond
        pats = torch.cat([c0, c1, c2, c3], dim=1)  # B, 4, H, W
        pat = pats.gather(1, y.view(B, 1, 1, 1).expand(B, 1, H, W))
        raw = pat * col
    else:
        # Band 4 (coarsest, rho in (0, 0.0625)): global spatial layout / dipole orientation
        # Use signed dipole orientations (0, 90, 180, 270 deg) for unambiguous global layout
        angles = torch.tensor([0.0, math.pi / 2, math.pi, 3 * math.pi / 2], device=dev)[y]
        jitter = (torch.rand(B, 1, 1, 1, device=dev, generator=gen) - 0.5) * 0.25
        ca = torch.cos(angles.view(B, 1, 1, 1) + jitter)
        sa = torch.sin(angles.view(B, 1, 1, 1) + jitter)
        # Fixed positive color balance so dipole polarity is class-identifying!
        col_pos = 0.5 + 0.5 * torch.rand(B, 3, 1, 1, device=dev, generator=gen)
        raw = (ca * xx + sa * yy) * col_pos

    proj = dec.project(raw, b)
    return _unit_rms(proj)


def generate_band_noise(dec, shape, b: int, gen: torch.Generator, device) -> torch.Tensor:
    eps = torch.randn(shape, device=device, generator=gen)
    return _unit_rms(dec.project(eps, b))


def make_dataset(task: str, split: str, n: int, seed: int, device="cpu", p_corr: float = 0.95):
    """Create a complete dataset tensor (x, y, s_star) on `device`.
    s_star is 1-based (1..S), or 0 for redundant training images where all bands carry y.
    """
    dec = make_bands("fft", 32, S, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    y = torch.randint(0, N_CLASSES, (n,), device=device, generator=gen)
    shape = (n, 3, 32, 32)

    # Pre-generate clean structured patterns and noise for all bands
    # Each band gets equal RMS = 0.20 so total image sits comfortably around 0.5 +/- 0.4
    AMP = 0.20
    bands = torch.zeros(S, n, 3, 32, 32, device=device)

    if task == "shortcut":
        # Ground truth s* varies per sample uniformly over {2, 3, 4} (0-based b in {1, 2, 3})
        b_star = torch.randint(1, S, (n,), device=device, generator=gen)
        s_star = b_star + 1
        # Fill bands 1..3: signal at b_star, energy-matched noise elsewhere
        for b in range(1, S):
            sig = generate_band_patterns(dec, y, b, gen)
            noi = generate_band_noise(dec, shape, b, gen, device)
            mask = (b_star == b).view(n, 1, 1, 1)
            bands[b] = torch.where(mask, sig, noi)
        # Band 0 (shortcut band)
        if split == "id":
            agree = torch.rand(n, device=device, generator=gen) < p_corr
            wrong = (y + torch.randint(1, N_CLASSES, (n,), device=device, generator=gen)) % N_CLASSES
            y_sc = torch.where(agree, y, wrong)
            bands[0] = generate_band_patterns(dec, y_sc, 0, gen)
        elif split == "clean":
            bands[0] = generate_band_noise(dec, shape, 0, gen, device)
        elif split == "conflict":
            y_sc = (y + torch.randint(1, N_CLASSES, (n,), device=device, generator=gen)) % N_CLASSES
            bands[0] = generate_band_patterns(dec, y_sc, 0, gen)
        else:
            raise KeyError(split)
    elif task == "redundant":
        if split == "train" or split == "id":
            s_star = torch.zeros(n, dtype=torch.long, device=device)
            for b in range(S):
                bands[b] = generate_band_patterns(dec, y, b, gen)
        elif split.startswith("keep"):
            bk = int(split[4:])
            s_star = torch.full((n,), bk + 1, dtype=torch.long, device=device)
            for b in range(S):
                if b == bk:
                    bands[b] = generate_band_patterns(dec, y, b, gen)
                else:
                    bands[b] = generate_band_noise(dec, shape, b, gen, device)
        elif split == "finecut":
            s_star = torch.full((n,), 3, dtype=torch.long, device=device)
            for b in range(S):
                bands[b] = (generate_band_noise(dec, shape, b, gen, device) if b in (0, 1)
                            else generate_band_patterns(dec, y, b, gen))
        elif split == "coarsecut":
            s_star = torch.full((n,), 2, dtype=torch.long, device=device)
            for b in range(S):
                bands[b] = (generate_band_noise(dec, shape, b, gen, device) if b in (2, 3)
                            else generate_band_patterns(dec, y, b, gen))
        else:
            raise KeyError(split)
    else:
        raise KeyError(task)

    x = 0.5 + AMP * bands.sum(0)
    return x, y, s_star


# ----------------------------------------------------------------------------------------
# Models & training utilities
# ----------------------------------------------------------------------------------------
def build_arch(arch: str) -> nn.Module:
    if arch == "cnn":
        net = ResNet(width=24, blocks=(2, 2, 2, 2), n_classes=N_CLASSES)
    elif arch == "vit":
        net = ViT(patch=4, dim=128, depth=4, heads=4, mlp=256, n_classes=N_CLASSES, img=32)
    elif arch == "mixer":
        net = Mixer(patch=4, dim=128, depth=6, tok=128, ch=256, n_classes=N_CLASSES, img=32)
    elif arch == "ssm":
        net = SSM(patch=4, dim=128, depth=4, n_classes=N_CLASSES, img=32)
    else:
        raise KeyError(arch)
    return net


def sample_kill(B, S, device, gen, p_clean=0.15):
    u = torch.rand(B, device=device, generator=gen)
    kind = torch.rand(B, device=device, generator=gen)
    j_f = torch.randint(0, S - 1, (B,), device=device, generator=gen)
    j_c = torch.randint(1, S, (B,), device=device, generator=gen)
    ar = torch.arange(S, device=device)[None]
    fine = ar <= j_f[:, None]
    coarse = ar >= j_c[:, None]
    rnd = torch.rand(B, S, device=device, generator=gen) < 0.5
    full = rnd.all(1)
    rnd[full, torch.randint(0, S, (int(full.sum()),), device=device, generator=gen)] = False
    empty = ~rnd.any(1)
    rnd[empty, torch.randint(0, S, (int(empty.sum()),), device=device, generator=gen)] = True
    kill = torch.where((kind < 0.4)[:, None], fine, torch.where((kind < 0.8)[:, None], coarse, rnd))
    kill = kill & (u >= p_clean)[:, None]
    return kill, fine, coarse, j_f, j_c


def apply_kill(dec, x, kill, gen):
    B = x.shape[0]
    mean, bands = dec.split(x)
    eps = torch.randn(x.shape, device=x.device, generator=gen)
    _, nb = dec.split(eps)
    e_t = bands.pow(2).sum(dim=(-2, -1), keepdim=True).sqrt()
    e_n = nb.pow(2).sum(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-8)
    repl = nb * (e_t / e_n)
    k = kill.T.view(dec.S, B, 1, 1, 1)
    bands = torch.where(k, repl, bands)
    return mean + bands.sum(0)


def js(ps):
    m = torch.clamp(sum(ps) / len(ps), 1e-7, 1.0).log()
    return sum(F.kl_div(m, p, reduction="batchmean") for p in ps) / len(ps)


def eval_split(model, dec, x, y, s_star, bs=256, return_mus=False):
    model.eval()
    n = len(x)
    perm1 = torch.as_tensor(np.random.RandomState(11).permutation(n), device=x.device)
    perm2 = torch.as_tensor(np.random.RandomState(23).permutation(n), device=x.device)
    donors = [x[perm1], x[perm2]]
    L = lens(model, dec, x, donors, y=y, bs=bs)
    G = grad_lens(model, dec, x, y=y, bs=bs)
    p_int = normalize(L["tv"])
    p_grad = normalize(G)
    mu_i, H_i = lens_stats(p_int)
    mu_g, H_g = lens_stats(p_grad)
    acc = float((L["p0"].argmax(-1) == y).float().mean())

    out = {
        "acc": acc,
        "p_int": p_int.mean(0).cpu().tolist(),
        "p_grad": p_grad.mean(0).cpu().tolist(),
        "mu_int": float(mu_i.mean()),
        "mu_grad": float(mu_g.mean()),
        "H_int": float(H_i.mean()),
        "H_grad": float(H_g.mean()),
        "Z_int": float(mu_i.var()),
        "Z_grad": float(mu_g.var()),
    }
    if (s_star > 0).all():
        sst = s_star.float()
        out["F_int"] = float((mu_i - sst).abs().mean())
        out["F_grad"] = float((mu_g - sst).abs().mean())
        # Target-band reliance p_{s*}
        idx = (s_star - 1).view(-1, 1)
        out["p_target_int"] = float(p_int.gather(1, idx).mean())
        out["p_target_grad"] = float(p_grad.gather(1, idx).mean())
        if float(sst.var()) > 1e-6:
            mi = mu_i.cpu().numpy()
            mg = mu_g.cpu().numpy()
            ss = sst.cpu().numpy()
            out["kappa_int"] = float(np.cov(mi, ss)[0, 1] / np.var(ss, ddof=1))
            out["kappa_grad"] = float(np.cov(mg, ss)[0, 1] / np.var(ss, ddof=1))
        # Per-s* breakdown
        per_s = {}
        for sv in sorted(s_star.unique().cpu().tolist()):
            m = s_star == sv
            per_s[str(sv)] = {
                "acc": float((L["p0"][m].argmax(-1) == y[m]).float().mean()),
                "mu_int": float(mu_i[m].mean()),
                "mu_grad": float(mu_g[m].mean()),
                "p_int": p_int[m].mean(0).cpu().tolist(),
                "p_grad": p_grad[m].mean(0).cpu().tolist(),
            }
        out["per_s"] = per_s
    if return_mus:
        return out, mu_i.cpu().numpy(), mu_g.cpu().numpy()
    return out


def run_one(task: str, arch: str, regime: str, seed: int, epochs: int, n_train: int, n_test: int,
            device: str, lam: float | None = None):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dec = make_bands("fft", 32, S, device)
    gen = torch.Generator(device=device).manual_seed(5000 + seed)

    xtr, ytr, _ = make_dataset(task, "id" if task == "shortcut" else "train", n_train, 100 + seed, device)
    model = build_arch(arch).to(device)
    bs = 256
    steps_per_ep = n_train // bs
    total = steps_per_ep * epochs
    lr = 3e-3 if arch == "cnn" else 1.5e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.2)
    if lam is None:
        lam = {"set": 4.0, "gradfocus": 2.0}.get(regime, 0.0)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_train, device=device, generator=gen)
        for step in range(steps_per_ep):
            idx = perm[step * bs:(step + 1) * bs]
            xc, y = xtr[idx], ytr[idx]
            if regime == "erm":
                loss = F.cross_entropy(model(xc), y)
            elif regime in ("band", "set"):
                k1, fine, coarse, jf, jc = sample_kill(len(y), S, device, gen)
                k2, *_ = sample_kill(len(y), S, device, gen)
                if regime == "set":
                    ar = torch.arange(S, device=device)[None]
                    cf = ar >= (jf[:, None] + 1)
                    cc = ar <= (jc[:, None] - 1)
                    use_c = (torch.rand(len(y), device=device, generator=gen) < 0.5) & k1.any(1)
                    is_fine = (k1 == fine).all(1) & k1.any(1)
                    is_coarse = (k1 == coarse).all(1) & k1.any(1) & ~is_fine
                    comp = torch.where(is_fine[:, None], cf, torch.where(is_coarse[:, None], cc, k2))
                    k2 = torch.where(use_c[:, None], comp, k2)
                v1 = apply_kill(dec, xc, k1, gen)
                v2 = apply_kill(dec, xc, k2, gen)
                l1, l2 = model(torch.cat([v1, v2])).chunk(2)
                loss = 0.5 * (F.cross_entropy(l1, y) + F.cross_entropy(l2, y))
                if regime == "set":
                    loss = loss + lam * js([F.softmax(l1, -1), F.softmax(l2, -1)])
            elif regime == "gradfocus":
                k1, *_ = sample_kill(len(y), S, device, gen)
                v = apply_kill(dec, xc, k1, gen).detach().requires_grad_(True)
                from contextlib import nullcontext
                ctx = (torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
                       if str(device).startswith("cuda") else nullcontext())
                with ctx:
                    logits = model(v)
                    ce = F.cross_entropy(logits, y)
                    g, = torch.autograd.grad(F.cross_entropy(logits, y, reduction="sum"), v, create_graph=True)
                _, bands = dec.split(v.detach())
                E = (g[None] * bands).sum(dim=(2, 3, 4)).abs().T
                p = E / E.sum(1, keepdim=True).clamp_min(1e-12)
                has = k1.any(1)
                pen = ((p * k1.float()).sum(1) * has.float()).sum() / has.float().sum().clamp_min(1)
                loss = ce + lam * pen
            else:
                raise KeyError(regime)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

    res = {"task": task, "arch": arch, "regime": regime, "seed": seed, "epochs": epochs,
           "lam": lam, "splits": {}}
    if task == "shortcut":
        for sp_i, sp in enumerate(["id", "clean", "conflict"]):
            xte, yte, ste = make_dataset(task, sp, n_test, 9000 + sp_i * 100 + seed, device)
            res["splits"][sp] = eval_split(model, dec, xte, yte, ste)
        # Local-global consistency C on clean split (fine=bands 1..2 vs coarse=bands 3..4)
        # and shortcut elasticity (reliance leaving band 0 when band 0 becomes noise)
        p_id = res["splits"]["id"]["p_int"][0]
        p_cl = res["splits"]["clean"]["p_int"][0]
        res["shortcut_elasticity_int"] = float(1.0 - p_cl / max(p_id, 1e-9))
        p_id_g = res["splits"]["id"]["p_grad"][0]
        p_cl_g = res["splits"]["clean"]["p_grad"][0]
        res["shortcut_elasticity_grad"] = float(1.0 - p_cl_g / max(p_id_g, 1e-9))
    else:
        mus_i, mus_g, ssts = [], [], []
        for sp_i, sp in enumerate(["id", "finecut", "coarsecut", "keep0", "keep1", "keep2", "keep3"]):
            xte, yte, ste = make_dataset(task, sp, n_test, 9000 + sp_i * 100 + seed, device)
            if sp.startswith("keep"):
                b = int(sp[4:])
                out_sp, mi, mg = eval_split(model, dec, xte, yte, ste, return_mus=True)
                res["splits"][sp] = out_sp
                mus_i.append(mi)
                mus_g.append(mg)
                ssts.append(np.full(len(xte), b + 1.0))
            else:
                res["splits"][sp] = eval_split(model, dec, xte, yte, ste)
        mus_i, mus_g, ssts = np.concatenate(mus_i), np.concatenate(mus_g), np.concatenate(ssts)
        res["kappa_int"] = float(np.cov(mus_i, ssts)[0, 1] / np.var(ssts, ddof=1))
        res["kappa_grad"] = float(np.cov(mus_g, ssts)[0, 1] / np.var(ssts, ddof=1))
        res["F_int"] = float(np.mean(np.abs(mus_i - ssts)))
        res["F_grad"] = float(np.mean(np.abs(mus_g - ssts)))
        pc = np.array(res["splits"]["id"]["p_int"])
        res["E_fine"] = float(1.0 - sum(res["splits"]["finecut"]["p_int"][:2]) / max(pc[:2].sum(), 1e-9))
        res["E_coarse"] = float(1.0 - sum(res["splits"]["coarsecut"]["p_int"][2:]) / max(pc[2:].sum(), 1e-9))

    res["seconds"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    fn = OUT / f"{task}_{arch}_{regime}_s{seed}.json"
    json.dump(res, open(fn, "w"), indent=1)
    if task == "shortcut":
        print(f"[P1-{task}] {arch:5s} {regime:9s} s{seed} {res['seconds']:5.1f}s | "
              f"ID={res['splits']['id']['acc']:.3f} CLN={res['splits']['clean']['acc']:.3f} "
              f"CNF={res['splits']['conflict']['acc']:.3f} | "
              f"kap_i={res['splits']['clean'].get('kappa_int',0):.3f} "
              f"F_i={res['splits']['clean'].get('F_int',0):.3f} "
              f"p_sc_id={res['splits']['id']['p_int'][0]:.2f}->{res['splits']['clean']['p_int'][0]:.2f}", flush=True)
    else:
        print(f"[P1-{task}] {arch:5s} {regime:9s} s{seed} {res['seconds']:5.1f}s | "
              f"ID={res['splits']['id']['acc']:.3f} FC={res['splits']['finecut']['acc']:.3f} "
              f"CC={res['splits']['coarsecut']['acc']:.3f} | "
              f"kap_i={res['kappa_int']:.3f} F_i={res['F_int']:.3f} "
              f"Ef={res['E_fine']:.3f} Ec={res['E_coarse']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="shortcut,redundant")
    ap.add_argument("--archs", default="cnn,vit,mixer,ssm")
    ap.add_argument("--regimes", default="erm,gradfocus,band,set")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--n_train", type=int, default=8192)
    ap.add_argument("--n_test", type=int, default=1024)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--skip_existing", action="store_true")
    a = ap.parse_args()
    for task in a.tasks.split(","):
        for arch in a.archs.split(","):
            for regime in a.regimes.split(","):
                for seed in [int(s) for s in a.seeds.split(",")]:
                    fn = OUT / f"{task}_{arch}_{regime}_s{seed}.json"
                    if a.skip_existing and fn.exists():
                        continue
                    run_one(task, arch, regime, seed, a.epochs, a.n_train, a.n_test, a.device)


if __name__ == "__main__":
    main()
