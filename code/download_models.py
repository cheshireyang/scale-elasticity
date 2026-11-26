"""Download additional timm cohort models (smallest first) and r50_zoo checkpoints.
Safe & resumable: skips existing files (> 1 MB).
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMM_DIR = ROOT / ".runtime" / "models" / "timm"
HF = "https://huggingface.co"


def curl_file(url: str, out: Path, min_bytes: int = 1_000_000, tries: int = 4) -> bool:
    if out.exists() and out.stat().st_size >= min_bytes:
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    for _ in range(tries):
        r = subprocess.run(
            ["curl", "-L", "-s", "-f", "-C", "-", "--connect-timeout", "20", "--max-time", "600",
             "--retry", "2", "-o", str(tmp), url]
        )
        if r.returncode == 0 and tmp.exists() and tmp.stat().st_size >= min_bytes:
            tmp.rename(out)
            return True
        if r.returncode == 22:
            break
    return False


def download_timm(name: str) -> tuple[str, bool]:
    out = TIMM_DIR / name / "model.safetensors"
    ok = curl_file(f"{HF}/timm/{name}/resolve/main/model.safetensors", out)
    return name, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="timm")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    whats = set(args.what.split(","))

    if "timm" in whats:
        sys.path.insert(0, str(ROOT / "code"))
        import timm_cohort
        pub = timm_cohort.published()
        models = sorted(timm_cohort.cohort(), key=lambda m: pub[m]["params"])
        todo = [m for m in models if not (TIMM_DIR / m / "model.safetensors").exists()]
        if args.limit:
            todo = todo[:args.limit]
        print(f"[timm] {len(models) - len(todo)}/{len(models)} cached; downloading {len(todo)} (smallest first)", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for name, ok in ex.map(download_timm, todo):
                print(f"[timm] {'OK  ' if ok else 'FAIL'} {name} ({pub[name]['params']:.1f}M)", flush=True)

    if "r50" in whats:
        sys.path.insert(0, str(ROOT / "code"))
        import r50_zoo
        r50_zoo.ZOO.mkdir(parents=True, exist_ok=True)
        names = r50_zoo.all_names()
        # Prioritize diverse non-HF sources (GDrive, Bitbucket SIN, Meta SSL/MoCo/DINO/SwAV, Zenodo) + timm R50s
        def _dl(n):
            return n, r50_zoo.download(n)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for n, ok in ex.map(_dl, names):
                print(f"[r50] {'OK  ' if ok else 'FAIL'} {n}", flush=True)


if __name__ == "__main__":
    main()
