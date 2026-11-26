"""High-resolution 224x224 ImageNet-20 (Imagenette + ImageWoof) causal scale-elastic fine-tuning
and S=6 interventional evaluation (FFT + zero-shot Haar + 8 real 224x224 corruptions).

Bridges Pillar 2 (224x224 pretrained ImageNet correlation) and Pillar 3 (causal intervention)
at exact 224x224 resolution and S=6 radial octave bands.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.v2 as T

from scale import make_bands, degrade, lens, normalize, lens_stats

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / ".runtime" / "data" / "imnet20"
OUT = ROOT / "results" / "imnet20"
S = 6

BACKBONES = {
    "resnet50": "resnet50.a1_in1k",
    "deit_small": "deit_small_patch16_224.fb_in1k",
}


class Wrapped(nn.Module):
    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def build_file_list(split: str):
    items = []
    class_dirs = []
    for sub in ("imagenette2-320", "imagewoof2-320"):
        root = DATA_DIR / sub / split
        if root.exists():
            for d in sorted(root.iterdir()):
                if d.is_dir():
                    class_dirs.append(d)
    classes = sorted({d.name for d in class_dirs})
    c2i = {c: i for i, c in enumerate(classes)}
    for d in class_dirs:
        y = c2i[d.name]
        for p in sorted(d.glob("*")):
            if p.suffix.lower() in (".jpeg", ".jpg", ".png"):
                items.append((str(p), y))
    return items, classes


class ImageNet20(Dataset):
    def __init__(self, items, train: bool, with_augmix: bool = False):
        self.items = items
        self.train = train
        self.with_augmix = with_augmix
        self.shm_dir = Path("/dev/shm/imnet20_cache")
        self.use_shm = (self.shm_dir / "READY").exists()
        self.shm_x = None
        self.shm_y = None
        if train:
            self.geo = T.Compose([
                T.RandomResizedCrop(224, scale=(0.5, 1.0)),
                T.RandomHorizontalFlip(),
            ])
            self.aug = T.AugMix() if with_augmix else None
        else:
            self.geo = T.Compose([
                T.Resize(256),
                T.CenterCrop(224),
            ])
            self.aug = None

    def __len__(self):
        return len(self.items)

    def _init_shm(self):
        stem = "train_256.npy" if self.train else "val_224.npy"
        ysty = "train_y.npy" if self.train else "val_y.npy"
        self.shm_x = np.load(self.shm_dir / stem, mmap_mode="r")
        self.shm_y = np.load(self.shm_dir / ysty, mmap_mode="r")

    def __getitem__(self, idx):
        if self.use_shm:
            if self.shm_x is None:
                self._init_shm()
            arr = self.shm_x[idx]
            y = int(self.shm_y[idx])
            if not self.train:
                return torch.from_numpy(np.array(arr, copy=True)).permute(2, 0, 1), y
            if self.aug is None:
                # Fast pure-tensor random crop (256->224) + flip (0 PIL overhead)
                t = torch.from_numpy(np.array(arr, copy=True)).permute(2, 0, 1)
                top = int(torch.randint(0, 33, (1,)).item())
                left = int(torch.randint(0, 33, (1,)).item())
                t = t[:, top:top + 224, left:left + 224]
                if torch.rand(1).item() < 0.5:
                    t = t.flip(-1)
                return t, y
            im = Image.fromarray(arr)
            im = self.geo(im)
            x1 = torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1)
            im2 = self.aug(im)
            x2 = torch.from_numpy(np.array(im2, copy=True)).permute(2, 0, 1)
            return x1, x2, y

        path, y = self.items[idx]
        with Image.open(path) as im:
            im = im.convert("RGB")
            im = self.geo(im)
            x1 = torch.from_numpy(np.array(im, copy=True)).permute(2, 0, 1)
            if self.aug is not None:
                im2 = self.aug(im)
                x2 = torch.from_numpy(np.array(im2, copy=True)).permute(2, 0, 1)
                return x1, x2, y
            return x1, y


def sample_kill_s6(B, S, device, gen, p_clean=0.2):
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


def apply_kill(dec, x, kill, gen, gamma_rng=(0.5, 2.0), p_zero=0.25):
    """Exact Parseval-equivalent single-IFFT band replacement (12x faster, 6x less VRAM)."""
    B = x.shape[0]
    mean = x.mean(dim=(-2, -1), keepdim=True)
    X = torch.fft.fft2((x - mean).float())
    eps = torch.randn(x.shape, device=x.device, generator=gen, dtype=torch.float32)
    E = torch.fft.fft2(eps)
    lo, hi = math.log(gamma_rng[0]), math.log(gamma_rng[1])
    gamma = torch.exp(torch.rand(B, device=x.device, generator=gen) * (hi - lo) + lo)
    zero = torch.rand(B, device=x.device, generator=gen) < p_zero
    scale = (gamma * (~zero).float()).view(B, 1, 1, 1)
    X_out = torch.zeros_like(X)
    for b in range(dec.S):
        mb = dec.masks[b]  # (H, W)
        xb = X * mb
        eb = E * mb
        e_t = xb.abs().pow(2).sum(dim=(-2, -1), keepdim=True).sqrt()
        e_n = eb.abs().pow(2).sum(dim=(-2, -1), keepdim=True).sqrt().clamp_min(1e-8)
        repl = eb * (e_t / e_n) * scale
        kb = kill[:, b].view(B, 1, 1, 1)
        X_out = X_out + torch.where(kb, repl, xb)
    return (mean + torch.fft.ifft2(X_out).real.to(x.dtype)).clamp(0.0, 1.0)


def js(ps):
    m = torch.clamp(sum(ps) / len(ps), 1e-7, 1.0).log()
    return sum(F.kl_div(m, p, reduction="batchmean") for p in ps) / len(ps)


def apr_recombine(xc: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Pairwise Amplitude-Phase Recombination (APR-P, Chen et al., ICCV 2021)."""
    B = xc.shape[0]
    perm = torch.randperm(B, device=xc.device, generator=gen)
    fc = torch.fft.fft2(xc.float(), dim=(-2, -1))
    fd = torch.fft.fft2(xc[perm].float(), dim=(-2, -1))
    unit_phase = fc / fc.abs().clamp_min(1e-8)
    recomb = torch.fft.ifft2(unit_phase * fd.abs(), dim=(-2, -1)).real
    return recomb.clamp(0.0, 1.0).to(xc.dtype)


def afa_augment(xc: torch.Tensor, gen: torch.Generator, mean_strength: float = 0.10) -> torch.Tensor:
    """Auxiliary Fourier-basis Augmentation (AFA, Vaish et al., CVPR 2024)."""
    B, C, H, W = xc.shape
    max_f = H // 4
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


def load_pretrained(arch_key: str, n_classes: int, dev: str):
    timm_name = BACKBONES[arch_key]
    local = ROOT / ".runtime" / "models" / "timm" / timm_name / "model.safetensors"
    if local.exists():
        net = timm.create_model(timm_name, pretrained=True, pretrained_cfg_overlay={"file": str(local)})
    else:
        net = timm.create_model(timm_name, pretrained=True)
    cfg = net.pretrained_cfg
    mean, std = cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
    net.reset_classifier(n_classes)
    return Wrapped(net, mean, std).to(dev)


# ---- Real 224x224 ImageNet-C-style corruptions across all 4 families (Noise, Blur, Weather, Digital) ----
def corrupt_batch(x_np: np.ndarray, kind: str, sev: int, rng: np.random.RandomState) -> np.ndarray:
    """x_np: float32 (N, 3, 224, 224) in [0, 1]. Returns corrupted float32 (N, 3, 224, 224)."""
    N = len(x_np)
    out = np.empty_like(x_np)
    if kind == "gaussian_noise":
        sig = [0.08, 0.12, 0.18, 0.26, 0.38][sev - 1]
        return np.clip(x_np + rng.normal(0, sig, size=x_np.shape).astype(np.float32), 0.0, 1.0)
    if kind == "shot_noise":
        c = [60, 25, 12, 5, 3][sev - 1]
        return np.clip(rng.poisson(x_np * c) / float(c), 0.0, 1.0).astype(np.float32)
    if kind == "impulse_noise":
        p = [0.03, 0.06, 0.09, 0.17, 0.27][sev - 1]
        u = rng.rand(N, 1, 224, 224)
        out = x_np.copy()
        out = np.where(u < p / 2, 0.0, np.where(u < p, 1.0, out))
        return out.astype(np.float32)
    if kind == "contrast":
        c = [0.4, 0.3, 0.2, 0.1, 0.05][sev - 1]
        m = x_np.mean(axis=(2, 3), keepdims=True)
        return np.clip((x_np - m) * c + m, 0.0, 1.0).astype(np.float32)
    if kind == "fog":
        a, t = [(1.5, 2.0), (2.0, 2.0), (2.5, 1.7), (2.5, 1.5), (3.0, 1.4)][sev - 1]
        # Smooth low-frequency plasma fog field
        base = rng.normal(0, 1, size=(N, 1, 14, 14)).astype(np.float32)
        fg = F.interpolate(torch.from_numpy(base), size=(224, 224), mode="bilinear", align_corners=False).numpy()
        fg = (fg - fg.min(axis=(2, 3), keepdims=True)) / (fg.max(axis=(2, 3), keepdims=True) - fg.min(axis=(2, 3), keepdims=True) + 1e-6)
        w = min(0.18 * a, 0.72)
        return np.clip((1.0 - w) * x_np + w * (0.65 + 0.35 * fg), 0.0, 1.0).astype(np.float32)
    for i in range(N):
        im = Image.fromarray((np.clip(x_np[i].transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8))
        if kind == "defocus_blur":
            r = [2.0, 3.0, 4.0, 5.5, 7.0][sev - 1]
            im = im.filter(ImageFilter.GaussianBlur(radius=r))
        elif kind == "pixelate":
            f = [0.6, 0.5, 0.4, 0.3, 0.25][sev - 1]
            sz = max(16, int(224 * f))
            im = im.resize((sz, sz), Image.BOX).resize((224, 224), Image.NEAREST)
        elif kind == "jpeg_compression":
            q = [25, 18, 15, 10, 7][sev - 1]
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            im = Image.open(buf).convert("RGB")
        out[i] = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return out


CORR_LIST = [
    ("gaussian_noise", "noise"), ("shot_noise", "noise"), ("impulse_noise", "noise"),
    ("defocus_blur", "blur"), ("fog", "weather"),
    ("contrast", "digital"), ("pixelate", "digital"), ("jpeg_compression", "digital"),
]

OFFICIAL_15 = [
    ("gaussian_noise", "noise"), ("shot_noise", "noise"), ("impulse_noise", "noise"),
    ("defocus_blur", "blur"), ("glass_blur", "blur"), ("motion_blur", "blur"), ("zoom_blur", "blur"),
    ("snow", "weather"), ("frost", "weather"), ("fog", "weather"), ("brightness", "weather"),
    ("contrast", "digital"), ("elastic_transform", "digital"), ("pixelate", "digital"), ("jpeg_compression", "digital"),
]
INC15_DIR = ROOT / ".runtime" / "data" / "imnet20_inc15"


@torch.no_grad()
def eval_acc(model, x_t: torch.Tensor, y_t: torch.Tensor, dev: str, bs: int = 128) -> float:
    c = 0
    for i in range(0, len(y_t), bs):
        xb = x_t[i:i + bs].to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb)
        c += (logits.float().argmax(-1).cpu() == y_t[i:i + bs]).sum().item()
    return float(c / len(y_t))


def _js_consistency(p, q):
    m = 0.5 * (p + q)
    kl1 = (p * (torch.log(p.clamp_min(1e-12)) - torch.log(m.clamp_min(1e-12)))).sum(-1)
    kl2 = (q * (torch.log(q.clamp_min(1e-12)) - torch.log(m.clamp_min(1e-12)))).sum(-1)
    return float((1.0 - 0.5 * (kl1 + kl2) / np.log(2.0)).mean())


@torch.no_grad()
def eval_lens_basis(model, x_cpu: torch.Tensor, y_cpu: torch.Tensor, basis: str, dev: str):
    dec = make_bands(basis, 224, S, dev)
    x_gpu = x_cpu.to(dev)
    yy = y_cpu.to(dev)
    N = len(y_cpu)
    perm = torch.as_tensor(np.random.RandomState(11).permutation(N), device=dev)
    conds = {"clean": []}
    for b in range(S):
        conds[f"kill{b}"] = [b]
    conds["finecut"] = [0, 1, 2]
    conds["coarsecut"] = [3, 4, 5]
    for b in range(S):
        conds[f"keep{b}"] = [c for c in range(S) if c != b]

    res = {}
    p0_cache = {}
    keep_mus, keep_sst = [], []
    for ci, (cname, kill) in enumerate(conds.items()):
        g = torch.Generator(device=dev).manual_seed(500 + ci)
        xd = degrade(dec, x_gpu, kill, 1.0, "noise", g) if kill else x_gpu
        donors = [xd[perm]]
        L = {k: [] for k in ("tv", "flip", "p0")}
        for i in range(0, N, 128):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                Li = lens(model, dec, xd[i:i + 128], [donors[0][i:i + 128]], bs=128)
            for k in L:
                L[k].append(Li[k].float())
        L = {k: torch.cat(v) for k, v in L.items()}
        p_int = normalize(L["tv"])
        mu, H = lens_stats(p_int)
        entry = {
            "acc": float((L["p0"].argmax(-1) == yy).float().mean()),
            "p_int": p_int.mean(0).cpu().tolist(),
            "mu_int": float(mu.mean()),
            "H_int": float(H.mean()),
        }
        if kill:
            entry["M_int"] = float(p_int[:, kill].sum(1).mean())
            entry["distract_flip"] = float(L["flip"][:, kill].max(1).values.mean())
        if cname in ("finecut", "coarsecut"):
            p0_cache[cname] = L["p0"].cpu()
        if cname.startswith("keep"):
            b = int(cname[4:])
            keep_mus.append(mu.cpu().numpy())
            keep_sst.append(np.full(N, b + 1.0))
        res[cname] = entry
    pc = np.array(res["clean"]["p_int"])
    el = {c: float(1.0 - res[c]["M_int"] / max(pc[k].sum(), 1e-9)) for c, k in conds.items() if k and not c.startswith("keep")}
    mus = np.concatenate(keep_mus)
    sst = np.concatenate(keep_sst)
    kappa = float(np.cov(mus, sst)[0, 1] / np.var(sst, ddof=1))
    F_err = float(np.mean(np.abs(mus - sst)))
    C_val = _js_consistency(p0_cache["finecut"], p0_cache["coarsecut"])
    return {
        "kappa_int": kappa,
        "F_int": F_err,
        "C_consistency": C_val,
        "E_fine": el["finecut"],
        "E_coarse": el["coarsecut"],
        "E_band": float(np.mean([el[f"kill{b}"] for b in range(S)])),
        "dflip_fine": res["finecut"]["distract_flip"],
        "acc_clean_sub": res["clean"]["acc"],
        "acc_finecut": res["finecut"]["acc"],
        "acc_coarsecut": res["coarsecut"]["acc"],
        "acc_keep_mean": float(np.mean([res[f"keep{b}"]["acc"] for b in range(S)])),
        "conds": res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet50", choices=list(BACKBONES))
    ap.add_argument("--regime", default="erm",
                    choices=["erm", "noise", "apr", "afa", "band", "set", "augmix", "augmix_band", "augmix_set"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lam", type=float, default=2.0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev = args.device
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    gen = torch.Generator(device=dev).manual_seed(2000 + args.seed)

    name = f"imnet20-{args.arch}-{args.regime}-e{args.epochs}-s{args.seed}"
    OUT.mkdir(parents=True, exist_ok=True)
    out_json = OUT / f"{name}.json"
    if out_json.exists():
        try:
            old = json.load(open(out_json))
            if "inc15_mean" in old:
                print("SKIP existing (with inc15)", name, flush=True)
                return
        except Exception:
            pass

    tr_items, classes = build_file_list("train")
    va_items, _ = build_file_list("val")
    print(f"{name}: train={len(tr_items)} val={len(va_items)} classes={len(classes)}", flush=True)

    with_am = args.regime in ("augmix", "augmix_band", "augmix_set")
    tr_ds = ImageNet20(tr_items, train=True, with_augmix=with_am)
    va_ds = ImageNet20(va_items, train=False, with_augmix=False)
    tr_loader = DataLoader(tr_ds, batch_size=args.bs, shuffle=True, drop_last=True,
                           num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    va_loader = DataLoader(va_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    raw_model = load_pretrained(args.arch, len(classes), dev)
    model = raw_model
    dec = make_bands("fft", 224, S, dev)
    lr = 2e-4 if args.arch == "resnet50" else 1e-4
    opt = torch.optim.AdamW(raw_model.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=len(tr_loader) * args.epochs, pct_start=0.15)
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16)

    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot_loss, corr, cnt = 0.0, 0, 0
        for batch in tr_loader:
            if with_am:
                x1, x2, y = batch
                xc = x1.to(dev, non_blocking=True).float() / 255.0
                xa = x2.to(dev, non_blocking=True).float() / 255.0
            else:
                x1, y = batch
                xc = x1.to(dev, non_blocking=True).float() / 255.0
                xa = None
            y = y.to(dev, non_blocking=True)
            r = args.regime
            if r == "erm":
                with amp:
                    logits = model(xc)
                loss = F.cross_entropy(logits.float(), y)
            elif r == "noise":
                sig = torch.rand(len(y), 1, 1, 1, device=dev, generator=gen) * 0.15
                xn = (xc + sig * torch.randn(xc.shape, device=dev, generator=gen)).clamp(0.0, 1.0)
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
                k1, fine, coarse, jf, jc = sample_kill_s6(len(y), S, dev, gen)
                k2, *_ = sample_kill_s6(len(y), S, dev, gen)
                if r == "set":
                    ar = torch.arange(S, device=dev)[None]
                    cf = ar >= (jf[:, None] + 1)
                    cc = ar <= (jc[:, None] - 1)
                    use_c = (torch.rand(len(y), device=dev, generator=gen) < 0.5) & k1.any(1)
                    is_f = (k1 == fine).all(1) & k1.any(1)
                    is_c = (k1 == coarse).all(1) & k1.any(1) & ~is_f
                    comp = torch.where(is_f[:, None], cf, torch.where(is_c[:, None], cc, k2))
                    k2 = torch.where(use_c[:, None], comp, k2)
                v = torch.cat([apply_kill(dec, xc, k1, gen), apply_kill(dec, xc, k2, gen)])
                with amp:
                    logits_all = model(v)
                l1, l2 = logits_all.float().chunk(2)
                loss = 0.5 * (F.cross_entropy(l1, y) + F.cross_entropy(l2, y))
                if r == "set":
                    loss = loss + args.lam * js([F.softmax(l1, -1), F.softmax(l2, -1)])
                logits = l1
            elif r == "augmix":
                with amp:
                    logits_all = model(torch.cat([xc, xa]))
                lc, la = logits_all.float().chunk(2)
                loss = F.cross_entropy(lc, y) + args.lam * js([F.softmax(lc, -1), F.softmax(la, -1)])
                logits = lc
            elif r in ("augmix_band", "augmix_set"):
                k1, fine, coarse, jf, jc = sample_kill_s6(len(y), S, dev, gen)
                k2, *_ = sample_kill_s6(len(y), S, dev, gen)
                ar = torch.arange(S, device=dev)[None]
                cf = ar >= (jf[:, None] + 1)
                cc = ar <= (jc[:, None] - 1)
                use_c = (torch.rand(len(y), device=dev, generator=gen) < 0.5) & k1.any(1)
                is_f = (k1 == fine).all(1) & k1.any(1)
                is_c = (k1 == coarse).all(1) & k1.any(1) & ~is_f
                comp = torch.where(is_f[:, None], cf, torch.where(is_c[:, None], cc, k2))
                k2 = torch.where(use_c[:, None], comp, k2)
                v = torch.cat([apply_kill(dec, xc, k1, gen), apply_kill(dec, xa, k2, gen)])
                with amp:
                    logits_all = model(v)
                l1, l2 = logits_all.float().chunk(2)
                loss = 0.5 * (F.cross_entropy(l1, y) + F.cross_entropy(l2, y))
                if r == "augmix_set" and args.lam > 0:
                    loss = loss + args.lam * js([F.softmax(l1, -1), F.softmax(l2, -1)])
                logits = l1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * len(y)
            corr += (logits.argmax(-1) == y).sum().item()
            cnt += len(y)
        if (ep + 1) in (1, args.epochs // 2, args.epochs):
            print(f"{name} ep={ep+1}/{args.epochs} loss={tot_loss/cnt:.3f} tr_acc={corr/cnt:.3f} t={time.time()-t0:.0f}s", flush=True)

    # ---- Evaluation ----
    model.eval()
    xs_val, ys_val = [], []
    for xb, yb in va_loader:
        xs_val.append(xb)
        ys_val.append(yb)
    X_val_u8 = torch.cat(xs_val)
    Y_val = torch.cat(ys_val)
    acc_clean = eval_acc(model, X_val_u8.float() / 255.0, Y_val, dev)

    # Fixed 256-image subset for S=6 FFT/Haar lens + Official 15-corruption Hendrycks ImageNet-C evaluation
    rng_s = np.random.RandomState(2026)
    c_idx = np.sort(rng_s.choice(len(Y_val), 512, replace=False))
    l_idx = c_idx[:256]
    X_lens = X_val_u8[l_idx].float() / 255.0
    Y_lens = Y_val[l_idx]
    fft_lens = eval_lens_basis(raw_model.eval(), X_lens, Y_lens, "fft", dev)
    haar_lens = eval_lens_basis(raw_model.eval(), X_lens, Y_lens, "haar", dev)

    # Official 15-corruption Hendrycks `imagecorruptions` evaluation (from pre-cached 400-image stratified set)
    inc15_corrs = {}
    inc15_fam = {}
    inc15_mean = float("nan")
    inc15_clean = float("nan")
    if (INC15_DIR / "labels.npy").exists():
        y15 = torch.from_numpy(np.load(INC15_DIR / "labels.npy")).long()
        x15_c = torch.from_numpy(np.load(INC15_DIR / "clean.npy")).float() / 255.0
        inc15_clean = eval_acc(raw_model, x15_c, y15, dev, bs=200)
        for cname, _ in OFFICIAL_15:
            sevs = []
            for sev in (1, 2, 3, 4, 5):
                arr = np.load(INC15_DIR / f"{cname}_s{sev}.npy")
                sevs.append(eval_acc(raw_model, torch.from_numpy(arr).float() / 255.0, y15, dev, bs=200))
            inc15_corrs[cname] = sevs
        for fam in ("noise", "blur", "weather", "digital"):
            vals = [np.mean(inc15_corrs[c]) for c, f in OFFICIAL_15 if f == fam and c in inc15_corrs]
            inc15_fam[fam] = float(np.mean(vals)) if vals else float("nan")
        inc15_mean = float(np.mean([np.mean(v) for v in inc15_corrs.values()]))
        corrs = inc15_corrs
        fam_acc = inc15_fam
        corr_mean = inc15_mean
    else:
        X_corr_np = (X_val_u8[c_idx].numpy().astype(np.float32) / 255.0)
        Y_corr = Y_val[c_idx]
        corrs = {}
        for cname, fam in CORR_LIST:
            sevs = [eval_acc(raw_model, torch.from_numpy(corrupt_batch(X_corr_np, cname, sev, np.random.RandomState(100 + sev))), Y_corr, dev)
                    for sev in (1, 2, 3, 4, 5)]
            corrs[cname] = sevs
        fam_acc = {fam: float(np.mean([np.mean(corrs[c]) for c, f in CORR_LIST if f == fam]))
                   for fam in ("noise", "blur", "weather", "digital")}
        corr_mean = float(np.mean([np.mean(corrs[c]) for c, _ in CORR_LIST]))

    res = {
        "name": name,
        "args": vars(args),
        "acc_clean": acc_clean,
        "corr_mean": corr_mean,
        "corr_families": fam_acc,
        "corrs": corrs,
        "inc15_clean": inc15_clean,
        "inc15_mean": inc15_mean,
        "inc15_families": inc15_fam,
        "inc15_corrs": inc15_corrs,
        "fft": fft_lens,
        "haar": haar_lens,
        "seconds": time.time() - t0,
    }
    json.dump(res, open(OUT / f"{name}.json", "w"), indent=1)
    print(f"DONE {name} | clean={acc_clean*100:.1f} inc15={inc15_mean*100:.1f} (N={inc15_fam.get('noise',0)*100:.1f} B={inc15_fam.get('blur',0)*100:.1f} W={inc15_fam.get('weather',0)*100:.1f} D={inc15_fam.get('digital',0)*100:.1f}) | FC={fft_lens['acc_finecut']*100:.1f} CC={fft_lens['acc_coarsecut']*100:.1f} | Eb={fft_lens['E_band']:.3f} kF={fft_lens['kappa_int']:.3f} kH={haar_lens['kappa_int']:.3f}", flush=True)


if __name__ == "__main__":
    main()
