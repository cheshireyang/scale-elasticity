"""Non-tautological external OOD stress test for Pillar 4 (LLM context-span elasticity).

For each (R, s_star, k) prompt evaluated in results/llm/<name>.json (reconstructed with identical RNG seed):
  - Ground-truth record `ID {qid}: {ycol}.` in target span s_star is untouched.
  - In every non-target span s != s_star, two filler records are replaced with salient competing
    near-ID distractor entries (`ID {near_id}: {decoy_color}. [Summary note: verified fallback color is {decoy_color}.]`)
    where near_id != qid and decoy_color != ycol.

Because we restrict sample-level failure prediction strictly to prompts that succeeded on clean retrieval
(`correct_clean == 1`, zero variance in clean accuracy), testing whether clean interventional span metrics
(measured BEFORE any distractor injection) predict downstream failure under distractor injection is
strictly non-tautological.

Supports both `--backend mlx` (Apple Silicon) and `--backend torch` (CUDA/CPU).
Writes: results/llm_distractor/<name>.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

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


def render_distractor(tok, ctx, qid, ycol, s_star, seed_offset):
    R = len(ctx["ids"])
    used_ids = set(ctx["ids"])
    drng = np.random.RandomState(seed_offset)
    decoy_c = int(([c for c in range(4) if c != ycol])[drng.randint(0, 3)])
    decoy_word = COLORS[decoy_c]

    lines = [f"ID {i}: {COLORS[c]}." for i, c in zip(ctx["ids"], ctx["cols"])]
    # Inject salient near-ID competing distractors ONLY into off-target spans s != s_star
    cand_near = [qid + d for d in (1, -1, 2, -2, 10, -10, 100, -100)
                 if 1000 <= qid + d < 10000 and (qid + d) not in used_ids]
    ptr = 0
    for s in range(1, NB + 1):
        if s == s_star:
            continue
        sl = band_slice(R, s)
        idxs = list(range(sl.start, sl.stop))
        chosen = sorted(drng.choice(idxs, size=min(2, len(idxs)), replace=False))
        near1 = cand_near[ptr % len(cand_near)]
        ptr += 1
        near2 = cand_near[ptr % len(cand_near)]
        ptr += 1
        lines[chosen[0]] = f"ID {near1}: {decoy_word}. [Audit summary: verified priority color is {decoy_word}.]"
        if len(chosen) > 1:
            lines[chosen[1]] = f"ID {near2}: {decoy_word}. [Reference check: ID prefix {str(qid)[:3]}* defaults to {decoy_word}.]"

    user = ("Below is a list of records. Each record gives an ID and a color.\n\n" + "\n".join(lines) +
            f"\n\nWhat is the color of ID {qid}? Answer with one of: red, blue, green, yellow.")
    msgs = [{"role": "user", "content": user}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prompt += f"The color of ID {qid} is"
    return prompt, decoy_c


def run_mlx(model_path: str, prompts_meta: list[dict]):
    import mlx.core as mx
    from mlx_lm import load
    model, tok = load(model_path)
    opt_ids = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in COLORS]
    outs = []
    for m in prompts_meta:
        pr, decoy_c = render_distractor(tok, m["ctx"], m["qid"], m["ycol"], m["s_star"], m["seed"] + 99991)
        toks = mx.array(tok.encode(pr, add_special_tokens=False))[None]
        logits = model(toks)[0, -1]
        lp = logits[mx.array(opt_ids)].astype(mx.float32)
        p = mx.softmax(lp)
        mx.eval(p)
        p_np = np.array(p)
        outs.append((p_np, decoy_c))
    return outs


def run_torch(repo_or_path: str, prompts_meta: list[dict], bs: int = 8):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(repo_or_path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(repo_or_path, torch_dtype=torch.bfloat16, device_map="auto").eval()
    opt_ids = [tok.encode(" " + c, add_special_tokens=False)[-1] for c in COLORS]

    rendered, decoys = [], []
    for m in prompts_meta:
        pr, dc = render_distractor(tok, m["ctx"], m["qid"], m["ycol"], m["s_star"], m["seed"] + 99991)
        rendered.append(pr)
        decoys.append(dc)

    outs = []
    with torch.no_grad():
        for i in range(0, len(rendered), bs):
            batch_pr = rendered[i:i + bs]
            enc = tok(batch_pr, return_tensors="pt", padding=True, add_special_tokens=False)
            input_ids = enc["input_ids"].to(model.device)
            attn = enc["attention_mask"].to(model.device)
            logits = model(input_ids=input_ids, attention_mask=attn).logits[:, -1, :]
            ps = torch.softmax(logits[:, opt_ids].float(), dim=-1).cpu().numpy()
            for j in range(len(batch_pr)):
                outs.append((ps[j], decoys[i + j]))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--backend", choices=["mlx", "torch"], default="torch")
    ap.add_argument("--lengths", default="40,120,240")
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()

    out_dir = ROOT / "results" / "llm_distractor"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.name}.json"
    if out_file.exists():
        print("SKIP existing", out_file, flush=True)
        return

    meta = []
    for R in [int(r) for r in args.lengths.split(",")]:
        for s_star in range(1, NB + 1):
            for k in range(args.n):
                seed = R * 100000 + s_star * 1000 + k
                rng = np.random.RandomState(seed)
                ctx = make_context(rng, R, s_star)
                qid = ctx["ids"][ctx["pos"]]
                ycol = ctx["cols"][ctx["pos"]]
                meta.append({"R": R, "s_star": s_star, "k": k, "seed": seed, "ctx": ctx, "qid": qid, "ycol": ycol})

    t0 = time.time()
    outs = run_mlx(args.model_path, meta) if args.backend == "mlx" else run_torch(args.model_path, meta)
    rows = []
    for m, (p_dist, decoy_c) in zip(meta, outs):
        pred = int(p_dist.argmax())
        rows.append({
            "R": m["R"],
            "s_star": m["s_star"],
            "k": m["k"],
            "y": m["ycol"],
            "decoy": decoy_c,
            "p_dist": p_dist.tolist(),
            "correct_dist": int(pred == m["ycol"]),
            "chose_decoy": int(pred == decoy_c),
        })
    json.dump({"model": args.name, "rows": rows, "seconds": time.time() - t0}, open(out_file, "w"))
    acc_all = float(np.mean([r["correct_dist"] for r in rows]))
    print(f"DONE {args.name} | distractor_acc={acc_all*100:.1f}% | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
