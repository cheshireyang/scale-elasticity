"""Train CIFAR-10 models under different training regimes.

Regimes
  erm        standard cross-entropy (crop+flip)
  noise      Gaussian pixel-noise augmentation, sigma ~ U(0, 0.1)   (Yin et al. 2019)
  band       2 band-degraded views, cross-entropy only               (data of SET, no objective)
  set        Scale-Elastic Training: 2 band-degraded views (complementary with p=0.5),
             cross-entropy + lambda * JS consistency                  (ours)
  augmix     AugMix (2-view JSD variant): CE(clean) + lambda * JS(clean, augmix)
  gradfocus  1 band-degraded view, CE + lambda * gradient attribution share on killed bands
             (the attribution-based L_zoom of the research plan)
  keep{b}    oracle: always keep only band b (others replaced by noise)  -> information probe
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import cifar10, to_float, gpu_crop_flip, ROOT
from models import make_model
from scale import make_bands

CKPT = ROOT / ".runtime" / "ckpt"


# ----------------------------------------------------------------------------- band sampler
def sample_kill(B, S, device, gen, p_clean=0.2):
    """Per-sample kill mask (B,S) following a mixture of fine-cut / coarse-cut / random."""
    u = torch.rand(B, device=device, generator=gen)
    kind = torch.rand(B, device=device, generator=gen)
    j_f = torch.randint(0, S - 1, (B,), device=device, generator=gen)       # kill 0..j_f
    j_c = torch.randint(1, S, (B,), device=device, generator=gen)           # kill j_c..S-1
    ar = torch.arange(S, device=device)[None]
    fine = ar <= j_f[:, None]
    coarse = ar >= j_c[:, None]
    rnd = torch.rand(B, S, device=device, generator=gen) < 0.5
    # repair random masks: not empty, not full
    full = rnd.all(1)
    rnd[full, torch.randint(0, S, (int(full.sum()),), device=device, generator=gen)] = False
    empty = ~rnd.any(1)
    rnd[empty, torch.randint(0, S, (int(empty.sum()),), device=device, generator=gen)] = True
    kill = torch.where((kind < 0.4)[:, None], fine, torch.where((kind < 0.8)[:, None], coarse, rnd))
    kill = kill & (u >= p_clean)[:, None]
    return kill, fine, coarse, j_f, j_c


def complement(kill_kind_fine, j_f, j_c, S, device):
    """Complementary kill sets: a fine-cut at j keeps j+1.. -> complement keeps 0..j."""
    ar = torch.arange(S, device=device)[None]
    comp_of_fine = ar >= (j_f[:, None] + 1)      # kill j_f+1..S-1 (keep 0..j_f)
    comp_of_coarse = ar <= (j_c[:, None] - 1)    # kill 0..j_c-1 (keep j_c..)
    return comp_of_fine, comp_of_coarse


def apply_kill(dec, x, kill, gen, gamma_rng=(0.5, 2.0), p_zero=0.25):
    """Destroy killed bands per sample: band-limited noise of energy gamma*||x_b|| (or zero)."""
    B = x.shape[0]
    mean, bands = dec.split(x)
    eps = torch.randn(x.shape, device=x.device, generator=gen)
    _, nb = dec.split(eps)
    e_t = bands.pow(2).sum(dim=(-2, -1), keepdim=True).sqrt()
    e_n = nb.pow(2).sum(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-8)
    lo, hi = math.log(gamma_rng[0]), math.log(gamma_rng[1])
    gamma = torch.exp(torch.rand(B, device=x.device, generator=gen) * (hi - lo) + lo)
    zero = torch.rand(B, device=x.device, generator=gen) < p_zero
    scale = (gamma * (~zero).float()).view(1, B, 1, 1, 1)
    repl = nb * (e_t / e_n) * scale
    k = kill.T.view(dec.S, B, 1, 1, 1)
    bands = torch.where(k, repl, bands)
    return mean + bands.sum(0)


def js(ps):
    m = torch.clamp(sum(ps) / len(ps), 1e-7, 1.0).log()
    return sum(F.kl_div(m, p, reduction="batchmean") for p in ps) / len(ps)


def apr_recombine(xc: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Pairwise Amplitude-Phase Recombination (APR-P, Chen et al., ICCV 2021):
    combines phase spectrum of xc with amplitude spectrum of a random batch donor."""
    B = xc.shape[0]
    perm = torch.randperm(B, device=xc.device, generator=gen)
    fc = torch.fft.fft2(xc.float(), dim=(-2, -1))
    fd = torch.fft.fft2(xc[perm].float(), dim=(-2, -1))
    unit_phase = fc / fc.abs().clamp_min(1e-8)
    recomb = torch.fft.ifft2(unit_phase * fd.abs(), dim=(-2, -1)).real
    return recomb.clamp(0.0, 1.0).to(xc.dtype)


def afa_augment(xc: torch.Tensor, gen: torch.Generator, mean_strength: float = 0.08) -> torch.Tensor:
    """Auxiliary Fourier-basis Augmentation (AFA, Vaish et al., CVPR 2024):
    adds per-channel random 2D planar Fourier waves with Exp-sampled strength."""
    B, C, H, W = xc.shape
    max_f = H // 2
    fx = torch.randint(-max_f, max_f + 1, (B, C, 1, 1), device=xc.device, generator=gen).float()
    fy = torch.randint(-max_f, max_f + 1, (B, C, 1, 1), device=xc.device, generator=gen).float()
    both_zero = (fx == 0) & (fy == 0)
    fx = torch.where(both_zero, torch.ones_like(fx), fx)
    phi = torch.rand((B, C, 1, 1), device=xc.device, generator=gen) * (2.0 * math.pi)
    u = torch.rand((B, C, 1, 1), device=xc.device, generator=gen).clamp_min(1e-6)
    sigma = -mean_strength * u.log()
    gy = torch.arange(H, device=xc.device, dtype=torch.float32).view(1, 1, H, 1) / float(H)
    gx = torch.arange(W, device=xc.device, dtype=torch.float32).view(1, 1, 1, W) / float(W)
    wave = math.sqrt(2.0) * torch.sin(2.0 * math.pi * (fx * gx + fy * gy) + phi)
    return (xc.float() + sigma * wave).clamp(0.0, 1.0).to(xc.dtype)


# ----------------------------------------------------------------------------- augmix data
class AugMixSet(torch.utils.data.Dataset):
    def __init__(self, seed):
        self.seed = seed
        self.x = None

    def __len__(self):
        return 50000

    def _load(self):
        from data import CACHE
        self.x = np.load(CACHE / "train-images.npy", mmap_mode="r")
        import torchvision.transforms.v2 as T
        self.geo = T.Compose([T.RandomCrop(32, padding=4, padding_mode="reflect"), T.RandomHorizontalFlip()])
        self.aug = T.AugMix()

    def __getitem__(self, i):
        if self.x is None:
            self._load()
        img = torch.from_numpy(np.array(self.x[i]))
        img = self.geo(img)
        return img, self.aug(img), i


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cnn")
    ap.add_argument("--regime", default="erm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--basis", default="fft", choices=["fft", "haar"])
    ap.add_argument("--p_comp", type=float, default=0.5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--max_steps", type=int, default=0)
    args = ap.parse_args()

    dev = args.device
    if str(dev).startswith("cuda"):
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    from contextlib import nullcontext
    amp = (torch.amp.autocast("cuda", dtype=torch.bfloat16)
           if str(dev).startswith("cuda") else nullcontext())
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=dev).manual_seed(1000 + args.seed)
    name = f"{args.arch}-{args.regime}{args.tag}-s{args.seed}"
    CKPT.mkdir(parents=True, exist_ok=True)

    xtr, ytr = cifar10("train")
    X = torch.as_tensor(xtr, device=dev)
    Y = torch.as_tensor(ytr, device=dev)
    N = len(Y)
    dec = make_bands(args.basis, 32, 4, dev)
    S = dec.S

    raw_model = make_model(args.arch).to(dev)
    if str(dev).startswith("cuda") and args.arch in ("cnn", "wrn40_2"):
        raw_model = raw_model.to(memory_format=torch.channels_last)
    if str(dev).startswith("cuda") and args.arch in ("cnn", "wrn40_2", "vit", "mixer") and args.regime != "gradfocus":
        model = torch.compile(raw_model)
    else:
        model = raw_model
    steps_per_epoch = N // args.bs if not args.max_steps else args.max_steps
    total = steps_per_epoch * args.epochs
    if args.arch == "wrn40_2":
        opt = torch.optim.SGD(raw_model.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total, eta_min=1e-6)
    elif args.arch == "cnn":
        opt = torch.optim.SGD(raw_model.parameters(), lr=0.1, momentum=0.9, nesterov=True, weight_decay=5e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=total, pct_start=0.2)
    else:
        opt = torch.optim.AdamW(raw_model.parameters(), lr=1e-3, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=total, pct_start=0.2)

    lam = args.lam
    if lam is None:
        lam = {"set": 6.0, "augmix": 6.0, "augmix_set": 2.0, "gradfocus": 1.0}.get(args.regime, 0.0)

    loader = None
    if args.regime in ("augmix", "augmix_band", "augmix_set"):
        ds = AugMixSet(args.seed)
        g = torch.Generator().manual_seed(args.seed)
        loader = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=True,
                                             num_workers=4, persistent_workers=True, generator=g,
                                             prefetch_factor=2)

    log = []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot, correct, count = 0.0, 0, 0
        if loader is not None:
            it = iter(loader)
        perm = torch.randperm(N, device=dev, generator=gen)
        for step in range(steps_per_epoch):
            if loader is not None:
                xc, xa, idx = next(it)
                y = Y[idx.to(dev)]
                xc = xc.to(dev).float() / 255
                xa = xa.to(dev).float() / 255
            else:
                idx = perm[step * args.bs:(step + 1) * args.bs]
                xc = gpu_crop_flip(X[idx].float() / 255, generator=gen)
                y = Y[idx]

            r = args.regime
            if r == "erm":
                with amp:
                    logits = model(xc)
                loss = F.cross_entropy(logits.float(), y)
            elif r == "noise":
                sig = torch.rand(len(y), 1, 1, 1, device=dev, generator=gen) * 0.1
                xn = xc + sig * torch.randn(xc.shape, device=dev, generator=gen)
                with amp:
                    logits = model(xn)
                loss = F.cross_entropy(logits.float(), y)
            elif r == "apr":
                x_apr = apr_recombine(xc, gen)
                with amp:
                    logits_all = model(torch.cat([xc, x_apr]))
                lc, la = logits_all.float().chunk(2)
                loss = 0.5 * (F.cross_entropy(lc, y) + F.cross_entropy(la, y))
                logits = lc
            elif r == "afa":
                x_afa = afa_augment(xc, gen)
                with amp:
                    logits_all = model(torch.cat([xc, x_afa]))
                lc, la = logits_all.float().chunk(2)
                loss = 0.5 * (F.cross_entropy(lc, y) + F.cross_entropy(la, y))
                logits = lc
            elif r in ("band", "set"):
                k1, fine, coarse, jf, jc = sample_kill(len(y), S, dev, gen)
                k2, *_ = sample_kill(len(y), S, dev, gen)
                if r == "set":
                    cf, cc = complement(None, jf, jc, S, dev)
                    use_c = (torch.rand(len(y), device=dev, generator=gen) < args.p_comp) & k1.any(1)
                    is_fine = (k1 == fine).all(1) & k1.any(1)
                    is_coarse = (k1 == coarse).all(1) & k1.any(1) & ~is_fine
                    comp = torch.where(is_fine[:, None], cf, torch.where(is_coarse[:, None], cc, k2))
                    k2 = torch.where(use_c[:, None], comp, k2)
                v = torch.cat([apply_kill(dec, xc, k1, gen), apply_kill(dec, xc, k2, gen)])
                with amp:
                    logits_all = model(v)
                l1, l2 = logits_all.float().chunk(2)
                loss = 0.5 * (F.cross_entropy(l1, y) + F.cross_entropy(l2, y))
                if r == "set":
                    loss = loss + lam * js([F.softmax(l1, -1), F.softmax(l2, -1)])
                logits = l1
            elif r == "augmix":
                with amp:
                    logits_all = model(torch.cat([xc, xa]))
                lc, la = logits_all.float().chunk(2)
                loss = F.cross_entropy(lc, y) + lam * js([F.softmax(lc, -1), F.softmax(la, -1)])
                logits = lc
            elif r in ("augmix_band", "augmix_set"):
                k1, fine, coarse, jf, jc = sample_kill(len(y), S, dev, gen)
                k2, *_ = sample_kill(len(y), S, dev, gen)
                cf, cc = complement(None, jf, jc, S, dev)
                use_c = (torch.rand(len(y), device=dev, generator=gen) < args.p_comp) & k1.any(1)
                is_fine = (k1 == fine).all(1) & k1.any(1)
                is_coarse = (k1 == coarse).all(1) & k1.any(1) & ~is_fine
                comp = torch.where(is_fine[:, None], cf, torch.where(is_coarse[:, None], cc, k2))
                k2 = torch.where(use_c[:, None], comp, k2)
                v = torch.cat([apply_kill(dec, xc, k1, gen), apply_kill(dec, xa, k2, gen)])
                with amp:
                    logits_all = model(v)
                l1, l2 = logits_all.float().chunk(2)
                loss = 0.5 * (F.cross_entropy(l1, y) + F.cross_entropy(l2, y))
                if r == "augmix_set" and lam > 0:
                    loss = loss + lam * js([F.softmax(l1, -1), F.softmax(l2, -1)])
                logits = l1
            elif r == "gradfocus":
                k1, *_ = sample_kill(len(y), S, dev, gen)
                v = apply_kill(dec, xc, k1, gen).requires_grad_(True)
                ctx = (torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
                       if str(dev).startswith("cuda") else nullcontext())
                with ctx:
                    with amp:
                        logits = model(v)
                    ce = F.cross_entropy(logits.float(), y)
                    g, = torch.autograd.grad(F.cross_entropy(logits.float(), y, reduction="sum"), v, create_graph=True)
                _, bands = dec.split(v.detach())
                E = (g[None] * bands).sum(dim=(2, 3, 4)).abs().T  # B,S
                p = E / E.sum(1, keepdim=True).clamp_min(1e-12)
                has = k1.any(1)
                pen = ((p * k1.float()).sum(1) * has.float()).sum() / has.float().sum().clamp_min(1)
                loss = ce + lam * pen
            elif r.startswith("keep"):
                b = int(r[4:])
                kill = torch.ones(len(y), S, dtype=torch.bool, device=dev)
                kill[:, b] = False
                v = apply_kill(dec, xc, kill, gen, gamma_rng=(1.0, 1.0), p_zero=0.0)
                with amp:
                    logits = model(v)
                loss = F.cross_entropy(logits.float(), y)
            else:
                raise KeyError(r)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y) if step % 20 == 0 else 0.0
            if step % 20 == 0:
                correct += (logits.argmax(-1) == y).sum().item()
                count += len(y)
        entry = {"epoch": ep + 1, "loss": tot / max(count, 1), "train_acc": correct / max(count, 1),
                 "time": time.time() - t0}
        log.append(entry)
        print(name, json.dumps(entry), flush=True)

    torch.save({"model": raw_model.state_dict(), "args": vars(args), "log": log}, CKPT / f"{name}.pt")
    print("saved", name, flush=True)


if __name__ == "__main__":
    main()
