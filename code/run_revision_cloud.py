"""Master cloud GPU runner for revision experiments on RTX 5090:
1. Pre-generates official 15-corruption Hendrycks `imagecorruptions` 224x224 benchmark (.runtime/data/imnet20_inc15).
2. Runs non-tautological LLM distractor-injection OOD probe on Qwen2.5-3B and Qwen2.5-7B.
3. Trains & evaluates standard WideResNet-40-2 (100 epochs, 3 seeds) across ERM, Noise, AugMix,
   APR (Chen et al. ICCV 2021), AFA (Vaish et al. CVPR 2024), Band-CE (lam=0), SET (lam=2, lam=6),
   and AugMix+Band-CE, plus PreAct ResNet-18 (50 epochs, 3 seeds) APR & AFA baselines.
4. Trains & evaluates 224x224 ImageNet-20 (ResNet-50 & DeiT-Small, 2 seeds, 9 regimes) on the
   official 15-corruption Hendrycks `imagecorruptions` suite + S=6 FFT & zero-shot Haar lens.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run_cmd(cmd: list[str], label: str) -> tuple[str, int, float]:
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        print(f"[FAIL {dt:.1f}s] {label}\n{p.stdout[-1500:]}", flush=True)
    else:
        tail = [ln for ln in p.stdout.strip().splitlines() if ln.strip()][-2:]
        print(f"[OK   {dt:.1f}s] {label} :: {' | '.join(tail)}", flush=True)
    return label, p.returncode, dt


def run_cifar_one(arch: str, regime: str, epochs: int, seed: int, tag: str, lam: float | None = None,
                  train_only: bool = False):
    name = f"{arch}-{regime}{tag}-s{seed}"
    out_main = ROOT / "results" / "cifar" / f"{name}.json"
    out_extra = ROOT / "results" / "cifar_extra" / f"{name}.json"
    ckpt = ROOT / ".runtime" / "ckpt" / f"{name}.pt"

    if not out_main.exists():
        if not ckpt.exists():
            cmd = [PY, "code/train_cifar.py", "--arch", arch, "--regime", regime,
                   "--epochs", str(epochs), "--seed", str(seed), f"--tag={tag}", "--device", "cuda"]
            if lam is not None:
                cmd += ["--lam", str(lam)]
            _, rc, _ = run_cmd(cmd, f"train {name}")
            if rc != 0:
                return name, rc
        if train_only:
            return name, 0
        _, rc, _ = run_cmd([PY, "code/eval_cifar.py", name], f"eval {name}")
        if rc != 0:
            return name, rc

    if not train_only and not out_extra.exists():
        _, rc, _ = run_cmd([PY, "code/eval_cifar_extra.py", name], f"extra {name}")
        if rc != 0:
            return name, rc
    return name, 0


def run_imnet20_one(arch: str, regime: str, seed: int, epochs: int = 12):
    name = f"imnet20-{arch}-{regime}-e{epochs}-s{seed}"
    out_p = ROOT / "results" / "imnet20" / f"{name}.json"
    if out_p.exists():
        try:
            d = json.load(open(out_p))
            if "inc15_mean" in d and d["inc15_mean"] == d["inc15_mean"]:
                print(f"[SKIP] {name} already has inc15_mean", flush=True)
                return name, 0
        except Exception:
            pass
    cmd = [PY, "code/train_imnet20.py", "--arch", arch, "--regime", regime,
           "--epochs", str(epochs), "--seed", str(seed), "--device", "cuda"]
    _, rc, _ = run_cmd(cmd, f"imnet20 {name}")
    return name, rc


def main():
    t_start = time.time()
    print("=== STEP 1: Build official 15-corruption Hendrycks ImageNet-C cache + /dev/shm cache ===", flush=True)
    inc15_done = (ROOT / ".runtime" / "data" / "imnet20_inc15" / "jpeg_compression_s5.npy").exists()
    if not inc15_done:
        _, rc, _ = run_cmd([PY, "code/build_imnet20_inc.py"], "build_imnet20_inc")
        if rc != 0:
            sys.exit(rc)
    else:
        print("[SKIP] imnet20_inc15 cache already complete", flush=True)
    if not Path("/dev/shm/imnet20_cache/READY").exists():
        _, rc, _ = run_cmd([PY, "code/cache_imnet20_shm.py"], "cache_imnet20_shm")
        if rc != 0:
            sys.exit(rc)

    print("=== STEP 2: Non-tautological LLM distractor probe (Qwen2.5-3B & 7B) ===", flush=True)
    for mname in ("qwen2.5-3b", "qwen2.5-7b"):
        mpath = ROOT / ".runtime" / "models" / mname
        if mpath.exists():
            run_cmd([PY, "code/llm_distractor_probe.py", "--name", mname,
                     "--model_path", str(mpath), "--backend", "torch"], f"llm_dist {mname}")

    print("=== STEP 3: 224x224 ImageNet-20 with Official 15-Corruption ImageNet-C ===", flush=True)
    im20_jobs = []
    for arch in ("resnet50", "deit_small"):
        for reg in ("erm", "noise", "augmix", "apr", "afa", "band", "set", "augmix_band", "augmix_set"):
            for s in (0, 1):
                im20_jobs.append((arch, reg, s, 10))

    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_imnet20_one, *jb) for jb in im20_jobs]
        for i, f in enumerate(as_completed(futs), 1):
            nm, rc = f.result()
            print(f"  [IM20 {i}/{len(im20_jobs)}] {nm} rc={rc} elapsed={(time.time()-t_start)/60:.1f}m", flush=True)

    print("=== STEP 4: CIFAR-10 WRN-40-2 (100ep, 2 seeds, 7 remaining regimes) ===", flush=True)
    has_c10c = (ROOT / ".runtime" / "data" / "cifar10c" / "CIFAR-10-C" / "labels.npy").exists()
    cifar_jobs = []
    wrn_specs = [
        ("noise", "-e100", None, (0, 1)),
        ("augmix", "-e100", 6.0, (0, 1)),
        ("apr", "-e100", None, (0, 1)),
        ("afa", "-e100", None, (0, 1)),
        ("band", "-e100", None, (0, 1)),
        ("set", "-e100", 2.0, (0, 1)),
        ("augmix_band", "-e100", 0.0, (0, 1)),
    ]
    for reg, tg, lam, seeds in wrn_specs:
        for s in seeds:
            cifar_jobs.append(("wrn40_2", reg, 100, s, tg, lam, not has_c10c))

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_cifar_one, *jb) for jb in cifar_jobs]
        for i, f in enumerate(as_completed(futs), 1):
            nm, rc = f.result()
            print(f"  [CIFAR {i}/{len(cifar_jobs)}] {nm} rc={rc} elapsed={(time.time()-t_start)/60:.1f}m", flush=True)

    print(f"=== ALL CLOUD REVISION JOBS COMPLETE in {(time.time()-t_start)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
