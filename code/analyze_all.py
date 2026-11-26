"""Master statistical analysis across all 4 experimental pillars + theory.

Computes exact tables, partial correlations, hierarchical regressions (Delta R^2,
nested F-tests, LOO-CV R^2), bootstrap 95% CIs, double-dissociation tests, and
LLM sample-level failure AUROCs.

Writes: results/summary_all.json
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import timm_cohort  # noqa: E402
from data import CORRUPTIONS, EXTRA, FAMILY  # noqa: E402


# ----------------------------------------------------------------------------------------
# Statistical helpers
# ----------------------------------------------------------------------------------------
def mean_ci(vals, n_boot=5000, seed=0):
    arr = np.asarray(vals, dtype=float)
    m = float(arr.mean())
    if len(arr) <= 1:
        return {"mean": m, "sd": 0.0, "ci_lo": m, "ci_hi": m, "n": int(len(arr))}
    sd = float(arr.std(ddof=1))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": m, "sd": sd, "ci_lo": float(lo), "ci_hi": float(hi), "n": int(len(arr))}


def partial_corr(x, y, Z, method="pearson"):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    Z = np.asarray(Z, dtype=float)
    if Z.ndim == 1:
        Z = Z[:, None]
    mask = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(Z), axis=1)
    x, y, Z = x[mask], y[mask], Z[mask]
    n = len(x)
    if n < Z.shape[1] + 4:
        return {"r": float("nan"), "p": float("nan"), "n": int(n)}
    if method == "spearman":
        x = stats.rankdata(x)
        y = stats.rankdata(y)
        Z = np.column_stack([stats.rankdata(Z[:, j]) for j in range(Z.shape[1])])
    A = np.column_stack([np.ones(n), Z])
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return {"r": float("nan"), "p": float("nan"), "n": int(n)}
    r = float(np.corrcoef(rx, ry)[0, 1])
    df = n - Z.shape[1] - 2
    t = r * math.sqrt(df / max(1.0 - r * r, 1e-12))
    p = float(2.0 * stats.t.sf(abs(t), df))
    # Bootstrap 95% CI on partial r
    rng = np.random.default_rng(42)
    rs = []
    for _ in range(2000):
        idx = rng.integers(0, n, size=n)
        Ab = A[idx]
        rxb = x[idx] - Ab @ np.linalg.lstsq(Ab, x[idx], rcond=None)[0]
        ryb = y[idx] - Ab @ np.linalg.lstsq(Ab, y[idx], rcond=None)[0]
        if np.std(rxb) > 1e-12 and np.std(ryb) > 1e-12:
            rs.append(np.corrcoef(rxb, ryb)[0, 1])
    lo, hi = np.percentile(rs, [2.5, 97.5]) if rs else (float("nan"), float("nan"))
    return {"r": r, "p": p, "ci_lo": float(lo), "ci_hi": float(hi), "n": int(n)}


def ols_fit(X, y):
    n = len(y)
    X2 = X if X.ndim == 2 else X[:, None]
    mu_x = X2.mean(axis=0, keepdims=True)
    sd_x = np.where(X2.std(axis=0, keepdims=True) > 1e-12, X2.std(axis=0, keepdims=True), 1.0)
    Xs = (X2 - mu_x) / sd_x
    A = np.column_stack([np.ones(n), Xs])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ beta
    rss = float(np.sum((y - pred) ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / max(tss, 1e-12)
    # Numerically exact hat-matrix diagonal via economy QR
    Q, _ = np.linalg.qr(A, mode="reduced")
    h = np.clip(np.sum(Q ** 2, axis=1), 0.0, 0.9999)
    loo_res = (y - pred) / (1.0 - h)
    r2_loo = 1.0 - float(np.sum(loo_res ** 2)) / max(tss, 1e-12)
    return {"beta": beta.tolist(), "rss": rss, "r2": float(r2), "r2_loo": float(r2_loo), "p_params": A.shape[1]}


def nested_f_test(X_base, X_add, y):
    mask = np.isfinite(y) & np.all(np.isfinite(X_base), axis=1) & np.all(np.isfinite(X_add), axis=1)
    Xb, Xa, y = X_base[mask], X_add[mask], y[mask]
    n = len(y)
    m0 = ols_fit(Xb, y)
    m1 = ols_fit(np.column_stack([Xb, Xa]), y)
    df1 = m1["p_params"] - m0["p_params"]
    df2 = n - m1["p_params"]
    if df2 <= 0 or m1["rss"] <= 1e-15:
        return {"delta_r2": m1["r2"] - m0["r2"], "F": float("nan"), "p": float("nan")}
    F = ((m0["rss"] - m1["rss"]) / df1) / (m1["rss"] / df2)
    p = float(stats.f.sf(F, df1, df2))
    return {
        "r2_base": m0["r2"],
        "r2_full": m1["r2"],
        "delta_r2": float(m1["r2"] - m0["r2"]),
        "r2_loo_base": m0["r2_loo"],
        "r2_loo_full": m1["r2_loo"],
        "delta_r2_loo": float(m1["r2_loo"] - m0["r2_loo"]),
        "F": float(F),
        "p": p,
        "n": int(n),
    }


def auroc(scores, labels):
    """Exact AUROC via Mann-Whitney U (labels in {0, 1})."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u, _ = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u / (len(pos) * len(neg)))


def auroc_with_p(scores, labels):
    """Exact AUROC + two-sided Mann-Whitney p-value + counts."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) < 2 or len(neg) < 2:
        return {"auroc": float("nan"), "p": float("nan"), "n_pos": int(len(pos)), "n_neg": int(len(neg))}
    u, p = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    return {"auroc": float(u / (len(pos) * len(neg))), "p": float(p),
            "n_pos": int(len(pos)), "n_neg": int(len(neg))}


def adjust_pvalues(p_list):
    """Return (bh_fdr_q, holm_p) arrays preserving NaNs for an iterable of p-values."""
    arr = np.asarray(p_list, dtype=float)
    q_out = np.full_like(arr, np.nan)
    h_out = np.full_like(arr, np.nan)
    valid = np.where(np.isfinite(arr))[0]
    m = len(valid)
    if m == 0:
        return q_out.tolist(), h_out.tolist()
    pv = arr[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    # Benjamini-Hochberg FDR
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    # Holm-Bonferroni FWER
    h = ranked * (m - np.arange(m))
    h = np.maximum.accumulate(h)
    h = np.clip(h, 0.0, 1.0)
    for idx_rank, orig_i in enumerate(valid[order]):
        q_out[orig_i] = q[idx_rank]
        h_out[orig_i] = h[idx_rank]
    return q_out.tolist(), h_out.tolist()


# ----------------------------------------------------------------------------------------
# Pillar 1 analysis
# ----------------------------------------------------------------------------------------
def analyze_pillar1():
    d = ROOT / "results" / "pillar1"
    if not d.exists():
        return {}
    out = {"shortcut": {}, "redundant": {}}
    for task in ("shortcut", "redundant"):
        groups = {}
        for f in sorted(d.glob(f"{task}_*.json")):
            r = json.load(open(f))
            key = f"{r['arch']}__{r['regime']}"
            groups.setdefault(key, []).append(r)
        for key, items in sorted(groups.items()):
            if task == "shortcut":
                out[task][key] = {
                    "n_seeds": len(items),
                    "acc_id": mean_ci([x["splits"]["id"]["acc"] for x in items]),
                    "acc_clean": mean_ci([x["splits"]["clean"]["acc"] for x in items]),
                    "acc_conflict": mean_ci([x["splits"]["conflict"]["acc"] for x in items]),
                    "kappa_int_clean": mean_ci([x["splits"]["clean"]["kappa_int"] for x in items]),
                    "kappa_grad_clean": mean_ci([x["splits"]["clean"]["kappa_grad"] for x in items]),
                    "F_int_clean": mean_ci([x["splits"]["clean"]["F_int"] for x in items]),
                    "F_grad_clean": mean_ci([x["splits"]["clean"]["F_grad"] for x in items]),
                    "p_target_int_clean": mean_ci([x["splits"]["clean"]["p_target_int"] for x in items]),
                    "p_sc_id_int": mean_ci([x["splits"]["id"]["p_int"][0] for x in items]),
                    "p_sc_clean_int": mean_ci([x["splits"]["clean"]["p_int"][0] for x in items]),
                    "p_sc_id_grad": mean_ci([x["splits"]["id"]["p_grad"][0] for x in items]),
                    "p_sc_clean_grad": mean_ci([x["splits"]["clean"]["p_grad"][0] for x in items]),
                    "shortcut_E_int": mean_ci([x["shortcut_elasticity_int"] for x in items]),
                    "shortcut_E_grad": mean_ci([x["shortcut_elasticity_grad"] for x in items]),
                    "Z_int_clean": mean_ci([x["splits"]["clean"]["Z_int"] for x in items]),
                }
            else:
                out[task][key] = {
                    "n_seeds": len(items),
                    "acc_id": mean_ci([x["splits"]["id"]["acc"] for x in items]),
                    "acc_finecut": mean_ci([x["splits"]["finecut"]["acc"] for x in items]),
                    "acc_coarsecut": mean_ci([x["splits"]["coarsecut"]["acc"] for x in items]),
                    "acc_keep_mean": mean_ci([np.mean([x["splits"][f"keep{b}"]["acc"] for b in range(4)]) for x in items]),
                    "kappa_int": mean_ci([x["kappa_int"] for x in items]),
                    "kappa_grad": mean_ci([x["kappa_grad"] for x in items]),
                    "F_int": mean_ci([x["F_int"] for x in items]),
                    "F_grad": mean_ci([x["F_grad"] for x in items]),
                    "E_fine": mean_ci([x["E_fine"] for x in items]),
                    "E_coarse": mean_ci([x["E_coarse"] for x in items]),
                    "p_id_int": np.mean([x["splits"]["id"]["p_int"] for x in items], axis=0).tolist(),
                }
    return out


# ----------------------------------------------------------------------------------------
# Pillar 2 analysis (timm cross-arch + r50 fixed-arch + Haar basis check)
# ----------------------------------------------------------------------------------------
def _extract_imnet_row(d):
    el = d["elasticity"]
    p_clean_g = d["lens"]["clean"]["p_grad"]
    return {
        "model": d["model"],
        "n": d["n"],
        "acc_v2_256": d["lens"]["clean"]["acc"] * 100.0,
        "Ef": float(el["finecut"]),
        "Ec": float(el["coarsecut"]),
        "Em": 0.5 * (float(el["finecut"]) + float(el["coarsecut"])),
        "E_kills": float(np.mean([el[f"kill{b}"] for b in range(6)])),
        "Ef_grad": float(1.0 - d["lens"]["finecut"]["M_grad"] / max(sum(p_clean_g[:3]), 1e-9)),
        "Ec_grad": float(1.0 - d["lens"]["coarsecut"]["M_grad"] / max(sum(p_clean_g[3:]), 1e-9)),
        "shape": float(d["shape_bias"]),
        "mu": float(d["lens"]["clean"]["mu_int"]),
        "Z": float(d["lens"]["clean"]["Z_int"]),
        "H": float(d["lens"]["clean"]["H_int"]),
        "C": float(d.get("C_consistency", float("nan"))),
        "dflip_f": float(d["lens"]["finecut"]["distract_flip"]),
        "dflip_c": float(d["lens"]["coarsecut"]["distract_flip"]),
        "inc_mean": float(np.mean(list(d["inc"].values())) * 100.0),
        "inc_noise": float(d["inc"]["gaussian_noise"] * 100.0),
        "inc_blur": float(d["inc"]["defocus_blur"] * 100.0),
        "inc_contrast": float(d["inc"]["contrast"] * 100.0),
        "inc_fog": float(d["inc"]["fog"] * 100.0),
    }


def _arch_family(name: str) -> str:
    lo = name.lower()
    if any(k in lo for k in ("mamba",)):
        return "SSM/Mamba"
    if any(k in lo for k in ("resmlp", "gmlp", "mixer")):
        return "MLP-Mixer"
    if any(k in lo for k in ("deit", "vit_", "cait", "xcit", "pit_", "coat_", "pvt_", "convit",
                             "levit", "tiny_vit", "efficientformer", "efficientvit", "poolformer",
                             "swiftformer", "shvit", "visformer", "swin", "maxvit", "coatnet",
                             "caformer", "eva02")):
        return "ViT/Hybrid"
    return "CNN"


def _analyze_cohort(rows, targets, id_key="in", fdr_targets=None):
    out = {"n_models": len(rows), "primary_predictor": "E_kills",
           "partial_id": {}, "partial_id_shape": {}, "hierarchical": {}}
    if len(rows) < 6:
        return out
    id_v = np.array([r[id_key] for r in rows], dtype=float)
    sh_v = np.array([r["shape"] for r in rows], dtype=float)
    preds = ["E_kills", "Em", "Ef", "Ec", "Ef_grad", "Ec_grad", "shape", "mu", "Z", "H", "C", "dflip_f"]
    for pr in preds:
        xv = np.array([r[pr] for r in rows], dtype=float)
        out["partial_id"][pr] = {}
        out["partial_id_shape"][pr] = {}
        for tg in targets:
            yv = np.array([r[tg] for r in rows], dtype=float)
            out["partial_id"][pr][tg] = partial_corr(xv, yv, id_v)
            if pr != "shape":
                out["partial_id_shape"][pr][tg] = partial_corr(xv, yv, np.column_stack([id_v, sh_v]))

    # Multiple-testing adjustments (BH-FDR q and Holm-Bonferroni p):
    # (1) Per-predictor across independent OOD targets (`fdr_targets`), especially primary pre-specified `E_kills`;
    # (2) Across the entire exploratory predictor x target matrix (`len(preds) * len(fdr_targets)` tests).
    ft = fdr_targets if fdr_targets is not None else targets
    mat_pairs = []
    mat_ps = []
    for pr in preds:
        pr_ps = [out["partial_id"][pr][tg]["p"] for tg in ft]
        pr_q, pr_h = adjust_pvalues(pr_ps)
        for tg, qv, hv in zip(ft, pr_q, pr_h):
            out["partial_id"][pr][tg]["q_fdr_targets"] = qv
            out["partial_id"][pr][tg]["p_holm_targets"] = hv
            mat_pairs.append((pr, tg))
            mat_ps.append(out["partial_id"][pr][tg]["p"])
    mat_q, mat_h = adjust_pvalues(mat_ps)
    for (pr, tg), qv, hv in zip(mat_pairs, mat_q, mat_h):
        out["partial_id"][pr][tg]["q_fdr_matrix"] = qv
        out["partial_id"][pr][tg]["p_holm_matrix"] = hv
    out["multiple_testing"] = {
        "fdr_targets": ft,
        "n_predictors": len(preds),
        "n_matrix_tests": len(mat_ps),
        "n_sig_fdr05_matrix": int(sum(1 for q in mat_q if np.isfinite(q) and q < 0.05)),
        "n_sig_holm05_matrix": int(sum(1 for h in mat_h if np.isfinite(h) and h < 0.05)),
    }

    # Hierarchical regression: Base = [ID], +Shape, +E_band(primary 1-df), +Elasticity(Ef, Ec, E_kills), +Both
    X_id = id_v[:, None]
    X_sh = sh_v[:, None]
    X_el = np.column_stack([[r["Ef"] for r in rows], [r["Ec"] for r in rows], [r["E_kills"] for r in rows]])
    X_el1 = np.array([r["E_kills"] for r in rows])[:, None]
    for tg in targets:
        yv = np.array([r[tg] for r in rows], dtype=float)
        out["hierarchical"][tg] = {
            "id_plus_shape": nested_f_test(X_id, X_sh, yv),
            "id_plus_Ekills": nested_f_test(X_id, X_el1, yv),
            "id_plus_E3": nested_f_test(X_id, X_el, yv),
            "id_shape_plus_Ekills": nested_f_test(np.column_stack([X_id, X_sh]), X_el1, yv),
            "id_shape_plus_E3": nested_f_test(np.column_stack([X_id, X_sh]), X_el, yv),
            "id_E3_plus_shape": nested_f_test(np.column_stack([X_id, X_el]), X_sh, yv),
        }
    return out


def analyze_pillar2():
    out = {}
    # Cohort A: timm
    pub = timm_cohort.published()
    td = ROOT / "results" / "imagenet" / "timm"
    timm_rows = []
    if td.exists():
        for f in sorted(td.glob("*.json")):
            d = json.load(open(f))
            if d["model"] not in pub or d["n"] < 256:
                continue
            r = _extract_imnet_row(d)
            p = pub[d["model"]]
            r.update({"in": p["in"], "v2": p["v2"], "r": p["r"], "sketch": p["sketch"], "a": p["a"],
                      "params": p["params"], "family": _arch_family(d["model"])})
            # Strictly non-noise external OOD composite (excludes all noise corruptions)
            r["non_noise_ood"] = float(np.mean([r["inc_blur"], r["inc_contrast"], r["inc_fog"], r["r"], r["sketch"], r["a"]]))
            timm_rows.append(r)
    timm_targs = ["inc_mean", "non_noise_ood", "inc_noise", "inc_blur", "inc_contrast", "inc_fog", "r", "sketch", "a", "v2"]
    timm_fdr_targs = ["inc_noise", "inc_blur", "inc_contrast", "inc_fog", "r", "sketch", "a"]
    out["timm"] = _analyze_cohort(timm_rows, timm_targs, fdr_targets=timm_fdr_targs)
    out["timm"]["rows"] = timm_rows

    # Cohort B: r50 zoo matched to gavrikov.csv
    gav_path = ROOT / ".runtime" / "data" / "published" / "gavrikov.csv"
    gav = {}
    if gav_path.exists():
        with open(gav_path) as fp:
            for row in csv.DictReader(fp):
                gav[row["model"]] = row
    rd = ROOT / "results" / "imagenet" / "r50"
    r50_rows = []
    if rd.exists():
        for f in sorted(rd.glob("*.json")):
            d = json.load(open(f))
            if d["n"] < 256:
                continue
            r = _extract_imnet_row(d)
            g = gav.get(d["model"])
            if g:
                def gf(k):
                    v = g.get(k, "")
                    return float(v) if v not in ("", None) else float("nan")
                r["in"] = gf("top1_acc/imagenet")
                r["v2"] = gf("top1_acc/imagenet-v2")
                r["r"] = gf("top1_acc/imagenet-r")
                r["sketch"] = gf("top1_acc/imagenet-sketch")
                r["a"] = gf("top1_acc/imagenet-a")
                # Full 19-corruption ImageNet-C mean from gavrikov.csv
                c_cols = [k for k in g if k.startswith("top1_acc/") and any(k.endswith(f"_{s}") for s in "12345")]
                c_vals = [gf(k) for k in c_cols]
                r["inc_full"] = float(np.nanmean(c_vals)) if c_vals else float("nan")
                # Frequency families in ImageNet-C
                for fam, keys in [
                    ("inc_gav_noise", ["gaussian_noise", "shot_noise", "impulse_noise", "speckle_noise"]),
                    ("inc_gav_blur", ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "gaussian_blur"]),
                    ("inc_gav_weather", ["snow", "frost", "fog", "spatter"]),
                    ("inc_gav_digital", ["brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression", "saturate"]),
                ]:
                    vals = [gf(f"top1_acc/{c}_{s}") for c in keys for s in range(1, 6) if f"top1_acc/{c}_{s}" in g]
                    r[fam] = float(np.nanmean(vals)) if vals else float("nan")
                r["non_noise_ood"] = float(np.nanmean([r["inc_gav_blur"], r["inc_gav_weather"], r["inc_gav_digital"], r["r"], r["sketch"], r["a"]]))
            r50_rows.append(r)
    r50_valid = [r for r in r50_rows if np.isfinite(r.get("in", float("nan")))]
    r50_targets = ["inc_full", "non_noise_ood", "inc_gav_noise", "inc_gav_blur", "inc_gav_weather", "inc_gav_digital",
                   "inc_mean", "r", "sketch", "a", "v2"]
    r50_fdr_targs = ["inc_gav_noise", "inc_gav_blur", "inc_gav_weather", "inc_gav_digital", "r", "sketch", "a"]
    out["r50"] = _analyze_cohort(r50_valid, r50_targets, fdr_targets=r50_fdr_targs)
    out["r50"]["rows"] = r50_rows
    # Subgroup diagnosis explaining why E_fine flips sign in Cohort B (multi-crop SSL frozen linear probes + clean focus shift)
    ssl_names = ("resnet50_dino", "resnet50_swav", "resnet50_moco_v3_1000ep")
    adv_keys = ("robust_", "fast_at", "free_at")
    sub_excl_ssl = [r for r in r50_valid if r["model"] not in ssl_names]
    sub_sup_aug = [r for r in r50_valid if r["model"] not in ssl_names and not any(k in r["model"] for k in adv_keys)]
    sub_ssl_only = [r for r in r50_valid if r["model"] in ssl_names]
    out["r50"]["subgroups"] = {
        "excl_ssl_linear_probes": {
            "n": len(sub_excl_ssl),
            "E_band_inc19": partial_corr([r["E_kills"] for r in sub_excl_ssl], [r["inc_full"] for r in sub_excl_ssl], [r["in"] for r in sub_excl_ssl]),
            "E_band_non_noise": partial_corr([r["E_kills"] for r in sub_excl_ssl], [r["non_noise_ood"] for r in sub_excl_ssl], [r["in"] for r in sub_excl_ssl]),
            "Ef_inc19": partial_corr([r["Ef"] for r in sub_excl_ssl], [r["inc_full"] for r in sub_excl_ssl], [r["in"] for r in sub_excl_ssl]),
            "Ec_inc19": partial_corr([r["Ec"] for r in sub_excl_ssl], [r["inc_full"] for r in sub_excl_ssl], [r["in"] for r in sub_excl_ssl]),
        },
        "supervised_and_aug_only": {
            "n": len(sub_sup_aug),
            "E_band_inc19": partial_corr([r["E_kills"] for r in sub_sup_aug], [r["inc_full"] for r in sub_sup_aug], [r["in"] for r in sub_sup_aug]),
            "E_band_non_noise": partial_corr([r["E_kills"] for r in sub_sup_aug], [r["non_noise_ood"] for r in sub_sup_aug], [r["in"] for r in sub_sup_aug]),
            "Ef_inc19": partial_corr([r["Ef"] for r in sub_sup_aug], [r["inc_full"] for r in sub_sup_aug], [r["in"] for r in sub_sup_aug]),
            "Ec_inc19": partial_corr([r["Ec"] for r in sub_sup_aug], [r["inc_full"] for r in sub_sup_aug], [r["in"] for r in sub_sup_aug]),
        },
        "ssl_linear_probe_means": {
            "n": len(sub_ssl_only),
            "models": [r["model"] for r in sub_ssl_only],
            "in_mean": float(np.mean([r["in"] for r in sub_ssl_only])) if sub_ssl_only else float("nan"),
            "inc19_mean": float(np.mean([r["inc_full"] for r in sub_ssl_only])) if sub_ssl_only else float("nan"),
            "Ef_mean": float(np.mean([r["Ef"] for r in sub_ssl_only])) if sub_ssl_only else float("nan"),
            "E_band_mean": float(np.mean([r["E_kills"] for r in sub_ssl_only])) if sub_ssl_only else float("nan"),
        },
    }

    # Basis invariance check (timm FFT vs Haar)
    hd = ROOT / "results" / "imagenet" / "timm_haar"
    if hd.exists() and timm_rows:
        fft_map = {r["model"]: r for r in timm_rows}
        pairs = []
        for f in sorted(hd.glob("*.json")):
            dh = json.load(open(f))
            if dh["model"] in fft_map:
                rh = _extract_imnet_row(dh)
                rf = fft_map[dh["model"]]
                pairs.append((rf, rh))
        if len(pairs) >= 4:
            out["basis_invariance"] = {"n": len(pairs)}
            for k in ("Ef", "Ec", "Em", "E_kills", "mu", "C"):
                vf = np.array([a[k] for a, _ in pairs])
                vh = np.array([b[k] for _, b in pairs])
                m = np.isfinite(vf) & np.isfinite(vh)
                if m.sum() >= 4:
                    rp, pp = stats.pearsonr(vf[m], vh[m])
                    rs, ps = stats.spearmanr(vf[m], vh[m])
                    out["basis_invariance"][k] = {"pearson_r": float(rp), "pearson_p": float(pp),
                                                  "spearman_rho": float(rs), "spearman_p": float(ps)}

    # Sample-size convergence audit (n=256 vs n=1000 on ImageNet-V2)
    n1k = ROOT / "results" / "imagenet" / "timm_n1000"
    if n1k.exists() and timm_rows:
        r256_map = {r["model"]: r for r in timm_rows}
        pairs = []
        for f in sorted(n1k.glob("*.json")):
            d1k = json.load(open(f))
            if d1k["model"] in r256_map:
                pairs.append((r256_map[d1k["model"]], _extract_imnet_row(d1k)))
        if len(pairs) >= 4:
            out["sample_convergence"] = {"n_models": len(pairs), "n_small": 256, "n_large": 1000}
            for k in ("E_kills", "Ef", "Ec", "dflip_f", "C", "mu", "acc_v2_256"):
                v1 = np.array([a[k] for a, _ in pairs], dtype=float)
                v2 = np.array([b[k] for _, b in pairs], dtype=float)
                m = np.isfinite(v1) & np.isfinite(v2)
                if m.sum() >= 4:
                    rp, pp = stats.pearsonr(v1[m], v2[m])
                    rs, ps = stats.spearmanr(v1[m], v2[m])
                    out["sample_convergence"][k] = {
                        "pearson_r": float(rp), "pearson_p": float(pp),
                        "spearman_rho": float(rs), "spearman_p": float(ps),
                        "mad": float(np.mean(np.abs(v1[m] - v2[m]))),
                    }
    return out


def analyze_imnet20():
    d = ROOT / "results" / "imnet20"
    if not d.exists():
        return {}
    rows = []
    for f in sorted(d.glob("*.json")):
        x = json.load(open(f))
        a = x["args"]
        inc_f = x.get("inc15_families", {})
        rows.append({
            "name": x["name"], "arch": a["arch"], "regime": a["regime"],
            "seed": a["seed"], "epochs": a["epochs"],
            "acc_clean": x["acc_clean"] * 100.0,
            "corr_mean": x["corr_mean"] * 100.0,
            "corr_noise": x["corr_families"]["noise"] * 100.0,
            "corr_blur": x["corr_families"]["blur"] * 100.0,
            "corr_weather": x["corr_families"]["weather"] * 100.0,
            "corr_digital": x["corr_families"]["digital"] * 100.0,
            "inc15_clean": x.get("inc15_clean", float("nan")) * 100.0,
            "inc15_mean": x.get("inc15_mean", float("nan")) * 100.0,
            "inc15_noise": inc_f.get("noise", float("nan")) * 100.0,
            "inc15_blur": inc_f.get("blur", float("nan")) * 100.0,
            "inc15_weather": inc_f.get("weather", float("nan")) * 100.0,
            "inc15_digital": inc_f.get("digital", float("nan")) * 100.0,
            "acc_finecut": x["fft"]["acc_finecut"] * 100.0,
            "acc_coarsecut": x["fft"]["acc_coarsecut"] * 100.0,
            "acc_keep_mean": x["fft"]["acc_keep_mean"] * 100.0,
            "E_fine": x["fft"]["E_fine"],
            "E_coarse": x["fft"]["E_coarse"],
            "E_band": x["fft"]["E_band"],
            "dflip_fine": x["fft"]["dflip_fine"],
            "kappa_fft": x["fft"]["kappa_int"],
            "F_fft": x["fft"]["F_int"],
            "C_fft": x["fft"]["C_consistency"],
            "kappa_haar": x["haar"]["kappa_int"],
            "E_band_haar": x["haar"]["E_band"],
            "E_fine_haar": x["haar"]["E_fine"],
            "C_haar": x["haar"]["C_consistency"],
        })
    grouped = {}
    for r in rows:
        grouped.setdefault(f"{r['arch']}__{r['regime']}", []).append(r)
    summary = {}
    num_keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and k not in ("seed", "epochs")] if rows else []
    for k, items in sorted(grouped.items()):
        summary[k] = {"n_seeds": len(items)}
        for nk in num_keys:
            vals = [it[nk] for it in items if np.isfinite(it[nk])]
            if vals:
                summary[k][nk] = mean_ci(vals)
    return {"rows": rows, "grouped": summary}


# ----------------------------------------------------------------------------------------
# Pillar 3 analysis (CIFAR-10 causal interventions)
# ----------------------------------------------------------------------------------------
def analyze_pillar3():
    cd = ROOT / "results" / "cifar"
    ed = ROOT / "results" / "cifar_extra"
    if not cd.exists():
        return {}
    rows = []
    for f in sorted(cd.glob("*.json")):
        d = json.load(open(f))
        args = d["args"]
        r = {
            "name": d["name"],
            "arch": args["arch"],
            "regime": args["regime"],
            "tag": args.get("tag", ""),
            "epochs": args["epochs"],
            "seed": args["seed"],
            "basis": args.get("basis", "fft"),
            "p_comp": args.get("p_comp", 0.5),
            "lam": args.get("lam"),
            "acc_test": d["acc_test"] * 100.0,
            "acc_10_1": d["acc_cifar10.1"] * 100.0,
            "acc_10_2": d["acc_cifar10.2"] * 100.0,
            "acc_finecut": d["lens"]["finecut"]["acc"] * 100.0,
            "acc_coarsecut": d["lens"]["coarsecut"]["acc"] * 100.0,
            "acc_keep_mean": float(np.mean([d["lens"][f"keep{b}"]["acc"] for b in range(4)]) * 100.0),
            "kappa_int": d["kappa_int"],
            "kappa_grad": d["kappa_grad"],
            "F_int": d["F_int"],
            "F_grad": d["F_grad"],
            "E_kills_int": float(np.mean(d["elasticity_int"])),
            "E_kills_grad": float(np.mean(d["elasticity_grad"])),
            "M_fine_int": d["lens"]["finecut"]["M_int"],
            "M_fine_grad": d["lens"]["finecut"]["M_grad"],
            "M_coarse_int": d["lens"]["coarsecut"]["M_int"],
            "M_coarse_grad": d["lens"]["coarsecut"]["M_grad"],
            "dflip_fine": d["lens"]["finecut"]["distract_flip"],
            "dflip_coarse": d["lens"]["coarsecut"]["distract_flip"],
            "mu_clean": d["lens"]["clean"]["mu_int"],
            "H_clean": d["lens"]["clean"]["H_int"],
        }
        pc = np.array(d["lens"]["clean"]["p_int"])
        pcg = np.array(d["lens"]["clean"]["p_grad"])
        r["E_fine_int"] = float(1.0 - r["M_fine_int"] / max(pc[:2].sum(), 1e-9))
        r["E_coarse_int"] = float(1.0 - r["M_coarse_int"] / max(pc[2:].sum(), 1e-9))
        r["E_fine_grad"] = float(1.0 - r["M_fine_grad"] / max(pcg[:2].sum(), 1e-9))
        r["E_coarse_grad"] = float(1.0 - r["M_coarse_grad"] / max(pcg[2:].sum(), 1e-9))
        if "c10c" in d and d["c10c"]:
            c15 = [np.mean(d["c10c"][c]) * 100.0 for c in CORRUPTIONS if c in d["c10c"]]
            c19 = [np.mean(d["c10c"][c]) * 100.0 for c in CORRUPTIONS + EXTRA if c in d["c10c"]]
            r["c10c_15"] = float(np.mean(c15)) if c15 else float("nan")
            r["c10c_19"] = float(np.mean(c19)) if c19 else float("nan")
            for fam in ("noise", "blur", "weather", "digital"):
                vals = [np.mean(d["c10c"][c]) * 100.0 for c in d["c10c"] if FAMILY.get(c) == fam]
                r[f"c10c_{fam}"] = float(np.mean(vals)) if vals else float("nan")
        # Merge extra (Haar & C & curves) if available
        ef = ed / f"{d['name']}.json"
        if ef.exists():
            ex = json.load(open(ef))
            r["C_fft"] = ex["fft"]["summary"]["C_consistency"]
            r["C_haar"] = ex["haar"]["summary"]["C_consistency"]
            r["kappa_haar"] = ex["haar"]["summary"]["kappa_int"]
            r["E_fine_haar"] = ex["haar"]["summary"]["E_fine_int"]
            r["E_coarse_haar"] = ex["haar"]["summary"]["E_coarse_int"]
        rows.append(r)

    # Group by (arch, regime, tag, epochs)
    grouped = {}
    for r in rows:
        key = f"{r['arch']}__{r['regime']}{r['tag']}__ep{r['epochs']}"
        grouped.setdefault(key, []).append(r)
    summary = {}
    num_keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and k not in ("epochs", "seed")] if rows else []
    for key, items in sorted(grouped.items()):
        summary[key] = {"n_seeds": len(items)}
        for nk in num_keys:
            vals = [x[nk] for x in items if nk in x and x[nk] is not None and np.isfinite(x[nk])]
            if vals:
                summary[key][nk] = mean_ci(vals)
    return {"rows": rows, "grouped": summary}


# ----------------------------------------------------------------------------------------
# Pillar 4 analysis (LLM context-span elasticity)
# ----------------------------------------------------------------------------------------
def analyze_pillar4():
    ld = ROOT / "results" / "llm"
    dd = ROOT / "results" / "llm_distractor"
    if not ld.exists():
        return {}
    out = {}
    cell_rows = []
    for f in sorted(ld.glob("*.json")):
        d = json.load(open(f))
        model = d["model"]
        rows = d["rows"]
        dist_map = {}
        df = dd / f"{model}.json"
        if df.exists():
            dx = json.load(open(df))
            for dr in dx["rows"]:
                dist_map[(dr["R"], dr["s_star"], dr["k"])] = dr
        by_R = {}
        pool_cc_offrel, pool_cc_F, pool_cc_dflip, pool_cc_fail = [], [], [], []
        for R in sorted(set(r["R"] for r in rows)):
            sub = [r for r in rows if r["R"] == R]
            tv = np.array([r["tv"] for r in sub], dtype=float)
            fl = np.array([r["flip"] for r in sub], dtype=float)
            sst = np.array([r["s_star"] for r in sub], dtype=float)
            corr = np.array([r["correct"] for r in sub], dtype=int)
            s_sum = tv.sum(axis=1, keepdims=True)
            p = np.where(s_sum > 1e-12, tv / np.maximum(s_sum, 1e-12), 0.25)
            idx = np.arange(1, 5, dtype=float)
            mu = (p * idx).sum(axis=1)
            F_err = np.abs(mu - sst)
            p_tgt = p[np.arange(len(sub)), sst.astype(int) - 1]
            off_rel = 1.0 - p_tgt
            # Distractor max flip (swapping any band != s* on clean input)
            dflip = np.array([max(fl[i, j] for j in range(4) if j != int(sst[i]) - 1) for i in range(len(sub))])
            kappa = float(np.cov(mu, sst)[0, 1] / np.var(sst, ddof=1)) if len(sub) > 2 else float("nan")

            has_dist = all((r["R"], r["s_star"], r["k"]) in dist_map for r in sub) and len(dist_map) > 0
            if has_dist:
                c_dist = np.array([dist_map[(r["R"], r["s_star"], r["k"])]["correct_dist"] for r in sub], dtype=int)
                decoy_hit = np.array([dist_map[(r["R"], r["s_star"], r["k"])]["chose_decoy"] for r in sub], dtype=int)
            else:
                c_dist = None
                decoy_hit = None

            per_s = {}
            for sv in (1, 2, 3, 4):
                m = sst == sv
                ps_entry = {
                    "n": int(m.sum()),
                    "acc": float(corr[m].mean()),
                    "mu": float(mu[m].mean()),
                    "F": float(F_err[m].mean()),
                    "p_target": float(p_tgt[m].mean()),
                    "p_vec": p[m].mean(axis=0).tolist(),
                    "dflip": float(dflip[m].mean()),
                }
                if c_dist is not None:
                    ps_entry["acc_dist"] = float(c_dist[m].mean())
                    ps_entry["decoy_rate"] = float(decoy_hit[m].mean())
                    cell_rows.append({
                        "model": model, "R": R, "s_star": sv,
                        "acc_clean": float(corr[m].mean()),
                        "acc_dist": float(c_dist[m].mean()),
                        "p_target": float(p_tgt[m].mean()),
                        "off_rel": float(off_rel[m].mean()),
                        "F": float(F_err[m].mean()),
                        "dflip": float(dflip[m].mean()),
                    })
                per_s[str(sv)] = ps_entry

            entry_R = {
                "n": len(sub),
                "acc": float(corr.mean()),
                "kappa": kappa,
                "F_mean": float(F_err.mean()),
                "p_target_mean": float(p_tgt.mean()),
                "dflip_mean": float(dflip.mean()),
                "auroc_F_fail": auroc(F_err, 1 - corr),
                "auroc_ptgt_succ": auroc(p_tgt, corr),
                "per_s": per_s,
            }
            if c_dist is not None:
                cc = corr == 1  # Strictly clean-correct prompts (zero variance in clean accuracy!)
                fail_dist_cc = 1 - c_dist[cc]
                entry_R["acc_dist"] = float(c_dist.mean())
                entry_R["decoy_rate"] = float(decoy_hit.mean())
                entry_R["retention_cc"] = float(c_dist[cc].mean()) if cc.any() else float("nan")
                entry_R["n_clean_correct"] = int(cc.sum())
                entry_R["n_cc_dist_fail"] = int(fail_dist_cc.sum())
                entry_R["nontaut_auroc_offrel_fail"] = auroc_with_p(off_rel[cc], fail_dist_cc)
                entry_R["nontaut_auroc_F_fail"] = auroc_with_p(F_err[cc], fail_dist_cc)
                entry_R["nontaut_auroc_dflip_fail"] = auroc_with_p(dflip[cc], fail_dist_cc)
                pool_cc_offrel.append(off_rel[cc])
                pool_cc_F.append(F_err[cc])
                pool_cc_dflip.append(dflip[cc])
                pool_cc_fail.append(fail_dist_cc)
            by_R[str(R)] = entry_R
        if pool_cc_fail:
            all_off = np.concatenate(pool_cc_offrel)
            all_F = np.concatenate(pool_cc_F)
            all_df = np.concatenate(pool_cc_dflip)
            all_fl = np.concatenate(pool_cc_fail)
            by_R["pooled_clean_correct"] = {
                "n_clean_correct": int(len(all_fl)),
                "n_dist_fail": int(all_fl.sum()),
                "retention_cc": float(1.0 - all_fl.mean()),
                "auroc_offrel_fail": auroc_with_p(all_off, all_fl),
                "auroc_F_fail": auroc_with_p(all_F, all_fl),
                "auroc_dflip_fail": auroc_with_p(all_df, all_fl),
            }
        out[model] = by_R
    if len(cell_rows) >= 12:
        ac = np.array([c["acc_clean"] for c in cell_rows])
        ad = np.array([c["acc_dist"] for c in cell_rows])
        pt = np.array([c["p_target"] for c in cell_rows])
        fe = np.array([c["F"] for c in cell_rows])
        dfv = np.array([c["dflip"] for c in cell_rows])
        out["_cross_cell_nontautological"] = {
            "n_cells": len(cell_rows),
            "partial_ptarget_to_accdist_given_clean": partial_corr(pt, ad, ac),
            "partial_F_to_accdist_given_clean": partial_corr(fe, ad, ac),
            "partial_dflip_to_accdist_given_clean": partial_corr(dfv, ad, ac),
        }
    return out


def main():
    summary = {
        "pillar1": analyze_pillar1(),
        "pillar2": analyze_pillar2(),
        "pillar3": analyze_pillar3(),
        "pillar3_imnet20": analyze_imnet20(),
        "pillar4": analyze_pillar4(),
    }
    tc_path = ROOT / "results" / "theory_corollary.json"
    if tc_path.exists():
        summary["theory_corollary"] = json.load(open(tc_path))
    out_path = ROOT / "results" / "summary_all.json"
    json.dump(summary, open(out_path, "w"), indent=1)
    print("Wrote", out_path)
    print("P1 shortcut groups:", len(summary["pillar1"].get("shortcut", {})),
          "redundant groups:", len(summary["pillar1"].get("redundant", {})))
    print("P2 timm models:", summary["pillar2"].get("timm", {}).get("n_models", 0),
          "r50 models:", summary["pillar2"].get("r50", {}).get("n_models", 0))
    print("P3 cifar runs:", len(summary["pillar3"].get("rows", [])))
    print("P4 llm models:", list(summary["pillar4"].keys()))


if __name__ == "__main__":
    main()
