"""Context-span lens for small language models (scale = distance from the query).

Run with the MLX environment:
  .runtime/llm-env/bin/python code/llm_lens.py --model qwen2.5-0.5b
Writes results/llm/<model>.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import mlx.core as mx
from mlx_lm import load

ROOT = Path(__file__).resolve().parents[1]
COLORS = ["red", "blue", "green", "yellow"]
NB = 4  # distance bands, 1 = nearest to the query


def make_context(rng, R, s_star, forbid=()):
    ids = rng.choice(np.arange(1000, 10000), size=R + 1, replace=False)
    ids = [int(i) for i in ids if int(i) not in forbid][:R]
    cols = rng.randint(0, 4, size=R)
    # band s covers indices [R - s*R/NB, R - (s-1)*R/NB)
    w = R // NB
    lo, hi = R - s_star * w, R - (s_star - 1) * w
    pos = int(rng.randint(lo, hi)) if s_star else None
    return {"ids": ids, "cols": cols.tolist(), "pos": pos}


def band_slice(R, s):
    w = R // NB
    return slice(R - s * w, R - (s - 1) * w)


def render(tok, ctx, qid):
    lines = [f"ID {i}: {COLORS[c]}." for i, c in zip(ctx["ids"], ctx["cols"])]
    user = ("Below is a list of records. Each record gives an ID and a color.\n\n" + "\n".join(lines) +
            f"\n\nWhat is the color of ID {qid}? Answer with one of: red, blue, green, yellow.")
    msgs = [{"role": "user", "content": user}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prompt += f"The color of ID {qid} is"
    return prompt


def option_probs(model, tok, prompt, opt_ids):
    toks = mx.array(tok.encode(prompt, add_special_tokens=False))[None]
    logits = model(toks)[0, -1]
    lp = logits[mx.array(opt_ids)].astype(mx.float32)
    p = mx.softmax(lp)
    mx.eval(p)
    return np.array(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-0.5b")
    ap.add_argument("--model_path", default="")
    ap.add_argument("--lengths", default="40,120,240")
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    mpath = a.model_path if a.model_path else str(ROOT / ".runtime" / "models" / a.model)
    model, tok = load(mpath)
    opt_ids = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in COLORS]
    rows = []
    t0 = time.time()
    for R in [int(r) for r in a.lengths.split(",")]:
        for s_star in range(1, NB + 1):
            for k in range(a.n):
                rng = np.random.RandomState(R * 100000 + s_star * 1000 + k)
                ctx = make_context(rng, R, s_star)
                qid = ctx["ids"][ctx["pos"]]
                ycol = ctx["cols"][ctx["pos"]]
                donor = make_context(np.random.RandomState(7 + R * 100000 + s_star * 1000 + k + 50_000_000), R, 0,
                                     forbid=(qid,))
                p0 = option_probs(model, tok, render(tok, ctx, qid), opt_ids)
                tv, dl, flip = [], [], []
                for s in range(1, NB + 1):
                    sl = band_slice(R, s)
                    c2 = {"ids": list(ctx["ids"]), "cols": list(ctx["cols"])}
                    c2["ids"][sl] = donor["ids"][sl]
                    c2["cols"][sl] = donor["cols"][sl]
                    p = option_probs(model, tok, render(tok, c2, qid), opt_ids)
                    tv.append(0.5 * float(np.abs(p - p0).sum()))
                    dl.append(float(-np.log(max(p[ycol], 1e-12)) + np.log(max(p0[ycol], 1e-12))))
                    flip.append(float(p.argmax() != p0.argmax()))
                rows.append({"R": R, "s_star": s_star, "k": k, "pos": ctx["pos"], "y": ycol,
                             "p0": p0.tolist(), "correct": int(p0.argmax() == ycol),
                             "tv": tv, "dloss": dl, "flip": flip})
            done = [r for r in rows if r["R"] == R and r["s_star"] == s_star]
            print(a.model, R, s_star, "acc", np.mean([r["correct"] for r in done]).round(3),
                  "tv", np.mean([r["tv"] for r in done], 0).round(3), f"{time.time() - t0:.0f}s", flush=True)
    out = ROOT / "results" / "llm"
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"model": a.model, "rows": rows}, open(out / f"{a.model}.json", "w"))


if __name__ == "__main__":
    main()
