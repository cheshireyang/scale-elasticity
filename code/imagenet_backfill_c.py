"""Backfill C_consistency and agree_fine_coarse for already-evaluated ImageNet JSON files."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from scale import make_bands, degrade
from imagenet_lens import load_model, load_inputs, predict, _js_consistency, CONDITIONS, OUT, S


def backfill(cohort="timm"):
    dec_cpu = make_bands("fft", 224, S, "cpu")
    d = OUT / cohort
    for f in sorted(d.glob("*.json")):
        res = json.load(open(f))
        if "C_consistency" in res:
            continue
        name = res["model"]
        n = res["n"]
        x, _ = load_inputs(n)
        model = load_model(cohort, name)
        ci_f = list(CONDITIONS).index("finecut")
        ci_c = list(CONDITIONS).index("coarsecut")
        xf = degrade(dec_cpu, x, CONDITIONS["finecut"], 1.0, "noise", torch.Generator().manual_seed(500 + ci_f))
        xc = degrade(dec_cpu, x, CONDITIONS["coarsecut"], 1.0, "noise", torch.Generator().manual_seed(500 + ci_c))
        pf = predict(model, xf)
        pc = predict(model, xc)
        C, agree = _js_consistency(pf, pc)
        res["C_consistency"] = C
        res["agree_fine_coarse"] = agree
        json.dump(res, open(f, "w"))
        print(f"[backfill] {name:42s} C={C:.3f} agree={agree:.3f}", flush=True)


if __name__ == "__main__":
    backfill(sys.argv[1] if len(sys.argv) > 1 else "timm")
