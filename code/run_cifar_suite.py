"""Pillar 3 orchestrator: train + evaluate CIFAR-10 causal intervention suite.

Suite:
  1. Primary CNN multi-seed (25 epochs, seeds 0,1,2):
       erm, noise, augmix, gradfocus, band, set
  2. Single-band oracle information probes (CNN, 25 epochs, seed 0):
       keep0, keep1, keep2, keep3
  3. Multi-architecture validation (ViT, MLP-Mixer, SSM; 30 epochs, seed 0):
       erm, noise, band, set, gradfocus
  4. SET mechanism & basis-transfer ablations (CNN, 25 epochs, seed 0):
       - set-nocomp  (p_comp = 0.0: independent band cuts + JS)
       - set-haar    (basis = haar: cross-basis transfer check!)
       - set-lam2    (lam = 2.0)
       - set-lam12   (lam = 12.0)

Skips any checkpoint / evaluation that already exists.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
CODE = ROOT / "code"
CKPT = ROOT / ".runtime" / "ckpt"
RES = ROOT / "results" / "cifar"
EXTRA = ROOT / "results" / "cifar_extra"


def run_cmd(cmd):
    print(">>>", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(CODE))
    if r.returncode != 0:
        print("FAILED:", cmd, "rc=", r.returncode, flush=True)
    return r.returncode == 0


def train_job(arch, regime, seed, epochs, tag="", extra_args=(), device="cuda"):
    name = f"{arch}-{regime}{tag}-s{seed}"
    pt = CKPT / f"{name}.pt"
    if not pt.exists():
        cmd = [PY, "-W", "ignore", "train_cifar.py",
               "--arch", arch, "--regime", regime, "--seed", str(seed),
               "--epochs", str(epochs), f"--tag={tag}", "--device", device] + list(extra_args)
        ok = run_cmd(cmd)
        if not ok:
            return None
    return name


def eval_job(name, with_extra=True):
    if not name:
        return
    if not (RES / f"{name}.json").exists():
        run_cmd([PY, "-W", "ignore", "eval_cifar.py", name])
    if with_extra and not (EXTRA / f"{name}.json").exists():
        run_cmd([PY, "-W", "ignore", "eval_cifar_extra.py", name])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all",
                    choices=["all", "cnn_main", "probes", "multiarch", "ablations", "eval_only",
                             "vit", "mixer", "ssm"])
    ap.add_argument("--cnn_epochs", type=int, default=60)
    ap.add_argument("--arch_epochs", type=int, default=80)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_eval", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    tag_main = f"-e{args.cnn_epochs}"
    tag_arch = f"-e{args.arch_epochs}"
    trained = []

    if args.part in ("all", "cnn_main"):
        for seed in seeds:
            for regime in ("erm", "noise", "band", "set", "augmix", "gradfocus"):
                nm = train_job("cnn", regime, seed, args.cnn_epochs, tag=tag_main, device=args.device)
                if nm:
                    trained.append((nm, True))

    if args.part in ("all", "probes"):
        for b in range(4):
            nm = train_job("cnn", f"keep{b}", 0, args.cnn_epochs, tag=tag_main, device=args.device)
            if nm:
                trained.append((nm, False))

    if args.part in ("all", "ablations"):
        abl = [
            ("set", f"{tag_main}-nocomp", ["--p_comp", "0.0"]),
            ("set", f"{tag_main}-haar", ["--basis", "haar"]),
            ("set", f"{tag_main}-lam2", ["--lam", "2.0"]),
            ("set", f"{tag_main}-lam12", ["--lam", "12.0"]),
        ]
        for seed in seeds:
            for reg, tg, ex in abl:
                nm = train_job("cnn", reg, seed, args.cnn_epochs, tag=tg, extra_args=ex, device=args.device)
                if nm:
                    trained.append((nm, True))

    if args.part in ("all", "multiarch", "vit", "mixer", "ssm"):
        archs = ("vit", "mixer", "ssm") if args.part in ("all", "multiarch") else (args.part,)
        for arch in archs:
            for seed in seeds:
                for regime in ("erm", "noise", "band", "set", "gradfocus"):
                    nm = train_job(arch, regime, seed, args.arch_epochs, tag=tag_arch, device=args.device)
                    if nm:
                        trained.append((nm, True))

    if args.part == "eval_only":
        for pt in sorted(CKPT.glob("*.pt")):
            nm = pt.stem
            if "-e" not in nm:
                continue
            want_extra = ("-keep" not in nm)
            eval_job(nm, with_extra=want_extra)
    elif not args.no_eval:
        for nm, want_extra in trained:
            eval_job(nm, with_extra=want_extra)


if __name__ == "__main__":
    main()
