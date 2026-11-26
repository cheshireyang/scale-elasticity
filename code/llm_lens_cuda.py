"""Context-span lens for CUDA LLMs (exact seed & prompt parity with code/llm_lens.py).

Usage:
  python code/llm_lens_cuda.py --repo Qwen/Qwen2.5-3B-Instruct --name qwen2.5-3b --lengths 40,120,240 --n 40
Writes results/llm/<name>.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
COLORS = ["red", "blue", "green", "yellow"]
NB = 4


def make_context(rng, R, s_star, forbid=()):
    ids = rng.choice(np.arange(1000, 10000), size=R + 1, replace=False)
    ids = [int(i) for i in ids if int(i) not in forbid][:R]
    cols = rng.randint(0, 4, size=R)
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


@torch.no_grad()
def option_probs_batch(model, tok, prompts, opt_ids):
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    input_ids = enc["input_ids"].to(model.device)
    attn = enc["attention_mask"].to(model.device)
    out = model(input_ids=input_ids, attention_mask=attn).logits
    # last non-pad position (left padding or right padding safe)
    if tok.padding_side == "left":
        last_logits = out[:, -1, :]
    else:
        lens = attn.sum(dim=1) - 1
        last_logits = out[torch.arange(len(prompts), device=model.device), lens]
    lp = last_logits[:, opt_ids].float()
    return torch.softmax(lp, dim=-1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--name", default="qwen2.5-3b")
    ap.add_argument("--lengths", default="40,120,240")
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.repo)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.repo, torch_dtype=torch.bfloat16, device_map="auto").eval()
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
                donor = make_context(np.random.RandomState(7 + R * 100000 + s_star * 1000 + k + 50_000_000),
                                     R, 0, forbid=(qid,))
                prompts = [render(tok, ctx, qid)]
                for s in range(1, NB + 1):
                    sl = band_slice(R, s)
                    c2 = {"ids": list(ctx["ids"]), "cols": list(ctx["cols"])}
                    c2["ids"][sl] = donor["ids"][sl]
                    c2["cols"][sl] = donor["cols"][sl]
                    prompts.append(render(tok, c2, qid))
                ps = option_probs_batch(model, tok, prompts, opt_ids)  # (5, 4)
                p0 = ps[0]
                tv, dl, flip = [], [], []
                for s in range(1, NB + 1):
                    p = ps[s]
                    tv.append(0.5 * float(np.abs(p - p0).sum()))
                    dl.append(float(-np.log(max(p[ycol], 1e-12)) + np.log(max(p0[ycol], 1e-12))))
                    flip.append(float(p.argmax() != p0.argmax()))
                rows.append({"R": R, "s_star": s_star, "k": k, "pos": ctx["pos"], "y": ycol,
                             "p0": p0.tolist(), "correct": int(p0.argmax() == ycol),
                             "tv": tv, "dloss": dl, "flip": flip})
            done = [r for r in rows if r["R"] == R and r["s_star"] == s_star]
            print(a.name, R, s_star, "acc", np.mean([r["correct"] for r in done]).round(3),
                  "tv", np.mean([r["tv"] for r in done], 0).round(3), f"{time.time() - t0:.0f}s", flush=True)
    out = ROOT / "results" / "llm"
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"model": a.name, "rows": rows}, open(out / f"{a.name}.json", "w"))


if __name__ == "__main__":
    main()
