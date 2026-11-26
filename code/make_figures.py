"""Generate all publication-grade figures (PDF + 300 DPI PNG) from results/summary_all.json
and raw experiment JSONs.

Writes to figures/fig1_*.pdf/.png ... figures/fig7_*.pdf/.png
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Clean publication styling (NeurIPS/ICML aesthetic)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito + Tol palette
PAL = {
    "erm": "#7F7F7F",
    "noise": "#E69F00",
    "augmix": "#56B4E9",
    "apr": "#AA3377",
    "afa": "#EE7733",
    "gradfocus": "#CC79A7",
    "band": "#009E73",
    "set": "#0072B2",
    "augmix_band": "#005F73",
    "augmix_set": "#111111",
    "red": "#D55E00",
    "CNN": "#0072B2",
    "ViT/Hybrid": "#D55E00",
    "MLP-Mixer": "#009E73",
    "SSM/Mamba": "#CC79A7",
}

REGIME_LABEL = {
    "erm": "ERM",
    "noise": "Noise Aug",
    "augmix": "AugMix",
    "apr": "APR-P",
    "afa": "AFA",
    "gradfocus": "GradFocus",
    "band": "Band-CE",
    "set": "SET",
    "augmix_band": "AugMix+Band",
    "augmix_set": "AugMix+SET",
}


def save(fig, stem):
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("Saved", stem, flush=True)


def residualize(y, Z):
    Z = np.asarray(Z, dtype=float)
    if Z.ndim == 1:
        Z = Z[:, None]
    A = np.column_stack([np.ones(len(y)), Z])
    return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]


# ----------------------------------------------------------------------------------------
# Fig 1: Theory (Theorem 1 Pareto frontier) + Real Interventional Lens State illustration
# ----------------------------------------------------------------------------------------
def fig1_theory():
    th = json.load(open(ROOT / "results" / "theory_sim.json"))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))

    # Panel A: Theorem 1 Pareto frontier
    ax = axes[0]
    e1_a = [f["analytic"][1] * 100 for f in th["fixed"]]
    e2_a = [f["analytic"][2] * 100 for f in th["fixed"]]
    e1_s = [f["err"][1] * 100 for f in th["fixed"][::4]]
    e2_s = [f["err"][2] * 100 for f in th["fixed"][::4]]
    ax.plot(e1_a, e2_a, color=PAL["erm"], lw=2.2, label="Fixed-focus Pareto frontier (analytic)")
    ax.scatter(e1_s, e2_s, color=PAL["erm"], s=18, alpha=0.8, zorder=3, label="Fixed-focus Monte Carlo ($n=2\\times 10^5$)")
    b1, b2 = th["bayes"]["1"] * 100, th["bayes"]["2"] * 100
    el1, el2 = th["elastic"]["1"] * 100, th["elastic"]["2"] * 100
    ax.scatter([b1], [b2], marker="*", s=180, color="#111111", zorder=6, label="Per-condition Bayes optimum")
    ax.scatter([el1], [el2], marker="D", s=65, color=PAL["set"], zorder=7, label="Elastic gating classifier")
    # Minimax point
    ex = [max(f["analytic"][1] - th["bayes"]["1"], f["analytic"][2] - th["bayes"]["2"]) for f in th["fixed"]]
    mi = int(np.argmin(ex))
    ax.scatter([e1_a[mi]], [e2_a[mi]], color=PAL["red"], s=55, zorder=5, label="Minimax fixed lens")
    ax.annotate(f"Minimax gap\n+{th['minimax_excess_fixed']*100:.1f} pp",
                xy=(e1_a[mi], e2_a[mi]), xytext=(e1_a[mi] + 7, e2_a[mi] + 8),
                arrowprops=dict(arrowstyle="->", color=PAL["red"], lw=1.1),
                fontsize=8, color=PAL["red"], fontweight="bold")
    ax.axvline(b1, color="#555555", ls=":", lw=0.9)
    ax.axhline(b2, color="#555555", ls=":", lw=0.9)
    ax.set_xlabel("Error under Band-1 Destruction $\\mathcal{E}_1$ (%)")
    ax.set_ylabel("Error under Band-2 Destruction $\\mathcal{E}_2$ (%)")
    ax.set_title("A. Fixed-Focus Pareto Frontier vs. Elastic Optimality")
    ax.set_xlim(13, 52)
    ax.set_ylim(4, 52)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Real CIFAR-10 lens state shift (ERM vs SET on clean, finecut, coarsecut)
    ax = axes[1]
    erm_f = sorted((ROOT / "results" / "cifar").glob("cnn-erm-e*-s0.json"))
    set_f = sorted((ROOT / "results" / "cifar").glob("cnn-set-e*-s0.json"))
    if erm_f and set_f:
        de = json.load(open(erm_f[-1]))
        ds = json.load(open(set_f[-1]))
        bands = np.arange(1, 5)
        w = 0.18
        for idx, (cond, lbl, alpha) in enumerate([("clean", "Clean", 0.55), ("finecut", "Fine-cut (kill 1,2)", 0.95), ("coarsecut", "Coarse-cut (kill 3,4)", 0.95)]):
            pe = de["lens"][cond]["p_int"]
            ps = ds["lens"][cond]["p_int"]
            if cond == "clean":
                ax.plot(bands, pe, "--o", color=PAL["erm"], lw=1.5, ms=4, label="ERM (clean)")
                ax.plot(bands, ps, "--s", color=PAL["set"], lw=1.5, ms=4, label="SET (clean)")
            elif cond == "finecut":
                ax.plot(bands, pe, "-o", color=PAL["red"], lw=2.0, ms=5, label="ERM (fine-cut)")
                ax.plot(bands, ps, "-s", color=PAL["set"], lw=2.2, ms=5.5, label="SET (fine-cut)")
            else:
                ax.plot(bands, pe, ":^", color=PAL["noise"], lw=1.8, ms=5, label="ERM (coarse-cut)")
                ax.plot(bands, ps, ":v", color=PAL["band"], lw=2.0, ms=5.5, label="SET (coarse-cut)")
        ax.set_xticks(bands)
        ax.set_xticklabels(["Band 1\n(Finest)", "Band 2\n(Mid-Fine)", "Band 3\n(Mid-Coarse)", "Band 4\n(Coarsest)"])
        ax.set_ylabel("Interventional Reliance $p_s$")
        ax.set_ylim(0, 0.92)
        ax.set_title("B. Lens Refocusing on CIFAR-10 (ResNet-18)")
        ax.legend(ncol=2, loc="upper right", fontsize=7.2, frameon=True, framealpha=0.94)
    else:
        ax.text(0.5, 0.5, "Awaiting CIFAR-10 results", ha="center", va="center")
    fig.tight_layout()
    save(fig, "fig1_theory_and_concept")


# ----------------------------------------------------------------------------------------
# Fig 2: Pillar 1 Controlled Multi-Architecture Discovery
# ----------------------------------------------------------------------------------------
def fig2_pillar1(summary):
    p1 = summary.get("pillar1", {})
    sc = p1.get("shortcut", {})
    rd = p1.get("redundant", {})
    if not sc:
        return
    archs = ["cnn", "vit", "mixer", "ssm"]
    arch_lbl = ["CNN", "ViT", "MLP-Mixer", "SSM"]
    regs = ["erm", "gradfocus", "band", "set"]

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.6))
    plt.subplots_adjust(wspace=0.30)

    # Panel A: Task 1A OOD-Clean accuracy across 4 architectures
    ax = axes[0]
    x = np.arange(len(archs))
    w = 0.19
    for ri, reg in enumerate(regs):
        means, errs = [], []
        for a in archs:
            g = sc.get(f"{a}__{reg}")
            if g:
                m = g["acc_clean"]["mean"] * 100
                lo, hi = g["acc_clean"]["ci_lo"] * 100, g["acc_clean"]["ci_hi"] * 100
                means.append(m)
                errs.append([max(0, m - lo), max(0, hi - m)])
            else:
                means.append(0)
                errs.append([0, 0])
        errs = np.array(errs).T
        ax.bar(x + (ri - 1.5) * w, means, w, yerr=errs, capsize=2.5,
               color=PAL[reg], label=REGIME_LABEL[reg], edgecolor="white", lw=0.5)
    ax.axhline(25, color="#888888", ls=":", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(arch_lbl)
    ax.set_ylabel("OOD-Clean Accuracy (%)")
    ax.set_ylim(0, 114)
    ax.set_title("A. Task 1A: Shortcut-Removed OOD")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=True, framealpha=0.94, ncol=2, fontsize=7.2)

    # Panel B: Gradient vs Interventional Dissociation on Task 1A
    ax = axes[1]
    reg_x = np.arange(len(regs))
    ki_m, kg_m = [], []
    for reg in regs:
        vals_i = [sc[f"{a}__{reg}"]["kappa_int_clean"]["mean"] for a in archs if f"{a}__{reg}" in sc]
        vals_g = [sc[f"{a}__{reg}"]["kappa_grad_clean"]["mean"] for a in archs if f"{a}__{reg}" in sc]
        ki_m.append(np.mean(vals_i) if vals_i else 0)
        kg_m.append(np.mean(vals_g) if vals_g else 0)
    ax.bar(reg_x - 0.18, ki_m, 0.34, color=PAL["set"], label="Interventional $\\kappa_{\\mathrm{int}}$")
    ax.bar(reg_x + 0.18, kg_m, 0.34, color=PAL["gradfocus"], alpha=0.88, label="Gradient $\\kappa_{\\mathrm{grad}}$")
    ax.set_xticks(reg_x)
    ax.set_xticklabels([REGIME_LABEL[r] for r in regs], rotation=12)
    ax.set_ylabel("Scale Tracking Gain $\\kappa$")
    ax.set_ylim(0.0, 0.85)
    ax.set_title("B. Gradient vs. Interventional Tracking")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.6)

    # Panel C: Task 1B Redundant Multi-Scale Single-Band Acc
    ax = axes[2]
    if rd:
        for ri, reg in enumerate(regs):
            means, errs = [], []
            for a in archs:
                g = rd.get(f"{a}__{reg}")
                if g:
                    m = g["acc_keep_mean"]["mean"] * 100
                    lo, hi = g["acc_keep_mean"]["ci_lo"] * 100, g["acc_keep_mean"]["ci_hi"] * 100
                    means.append(m)
                    errs.append([max(0, m - lo), max(0, hi - m)])
                else:
                    means.append(0)
                    errs.append([0, 0])
            errs = np.array(errs).T
            ax.bar(x + (ri - 1.5) * w, means, w, yerr=errs, capsize=2.5,
                   color=PAL[reg], label=REGIME_LABEL[reg], edgecolor="white", lw=0.5)
        ax.axhline(25, color="#888888", ls=":", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(arch_lbl)
        ax.set_ylabel("Mean Single-Band Accuracy (%)")
        ax.set_ylim(0, 108)
        ax.set_title("C. Task 1B: Redundant Single-Band Survival")
    fig.tight_layout()
    save(fig, "fig2_pillar1_controlled")


# ----------------------------------------------------------------------------------------
# Fig 3: Pillar 2A Cross-Architecture timm Cohort (Pre-specified E_band + Matrix BH-FDR)
# ----------------------------------------------------------------------------------------
def fig3_pillar2_timm(summary):
    t = summary.get("pillar2", {}).get("timm", {})
    rows = t.get("rows", [])
    if len(rows) < 10:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.85), gridspec_kw={"width_ratios": [1.0, 1.0, 1.42]})
    in_v = np.array([r["in"] for r in rows])
    ek = np.array([r["E_kills"] for r in rows])
    fams = [r["family"] for r in rows]

    def res_scatter(ax, x, y, xlabel, ylabel, title, stat_dict, box_loc="left"):
        rx = residualize(x, in_v)
        ry = residualize(y, in_v)
        for fam in ["CNN", "ViT/Hybrid", "MLP-Mixer", "SSM/Mamba"]:
            m = np.array([f == fam for f in fams])
            if m.any():
                ax.scatter(rx[m], ry[m], color=PAL[fam], s=36, alpha=0.86, edgecolors="white", lw=0.5, label=fam)
        slope, intercept = np.polyfit(rx, ry, 1)
        xs = np.linspace(rx.min(), rx.max(), 100)
        ax.plot(xs, slope * xs + intercept, color="#222222", lw=1.6)
        r_v = stat_dict["r"]
        q_v = stat_dict.get("q_fdr_matrix", stat_dict.get("p", 1.0))
        q_str = f"q_{{\\mathrm{{FDR}}}} < 10^{{{int(math.floor(math.log10(max(q_v, 1e-16))))}}}" if q_v < 1e-3 else f"q_{{\\mathrm{{FDR}}}} = {q_v:.3f}"
        bx, ha = (0.04, "left") if box_loc == "left" else (0.96, "right")
        ax.text(bx, 0.95, f"Partial $r = {r_v:+.2f}$\n${q_str}$ ($N={len(rows)}$)",
                transform=ax.transAxes, va="top", ha=ha, fontsize=7.9,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92))
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    # Panel A: Primary pre-specified E_band vs Non-Noise External OOD Composite
    st_nn = dict(t["partial_id"]["E_kills"]["non_noise_ood"])
    st_nn["q_fdr_matrix"] = st_nn.get("p", 1.0)  # composite summary; show exact p
    rx = residualize(ek, in_v)
    ry = residualize(np.array([r["non_noise_ood"] for r in rows]), in_v)
    ax = axes[0]
    for fam in ["CNN", "ViT/Hybrid", "MLP-Mixer", "SSM/Mamba"]:
        m = np.array([f == fam for f in fams])
        if m.any():
            ax.scatter(rx[m], ry[m], color=PAL[fam], s=36, alpha=0.86, edgecolors="white", lw=0.5, label=fam)
    slp, icp = np.polyfit(rx, ry, 1)
    xs = np.linspace(rx.min(), rx.max(), 100)
    ax.plot(xs, slp * xs + icp, color="#222222", lw=1.6)
    p_nn = st_nn["p"]
    p_str = f"p < 10^{{{int(math.floor(math.log10(max(p_nn, 1e-16))))}}}" if p_nn < 1e-3 else f"p = {p_nn:.3f}"
    ax.text(0.04, 0.95, f"Partial $r = {st_nn['r']:+.2f}$\n${p_str}$ ($N={len(rows)}$)",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92))
    ax.set_xlabel("Primary Elasticity $E_{\\mathrm{band}}$ (ID-resid.)")
    ax.set_ylabel("Non-Noise OOD Composite (%, ID-resid.)")
    ax.set_title("A. $E_{\\mathrm{band}}$ Predicts Non-Noise OOD")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.0)

    res_scatter(axes[1], np.array([r["dflip_f"] for r in rows]), np.array([r["a"] for r in rows]),
                "Distractor Flip Rate $\\mathrm{dflip}_{\\mathrm{fine}}$ (ID-resid.)",
                "ImageNet-A Acc. (%, ID-resid.)",
                "B. Distractor Flip Predicts ImageNet-A",
                t["partial_id"]["dflip_f"]["a"], box_loc="right")

    # Panel C: Partial correlation heatmap with matrix-wide BH-FDR significance stars
    ax = axes[2]
    pred_keys = ["E_kills", "Ef", "dflip_f", "C", "shape", "Ef_grad", "mu", "Z", "H"]
    pred_lbls = ["$E_{\\mathrm{band}}$ (Primary)", "$E_{\\mathrm{fine}}$ (Sub-diag.)", "Distr. Flip",
                 "Consist. $C$", "Shape Bias", "$E_{\\mathrm{fine}}^{\\mathrm{grad}}$",
                 "Static $\\mu$", "Static $Z$", "Static $H$"]
    targs = ["inc_noise", "inc_blur", "inc_contrast", "inc_fog", "r", "sketch", "a"]
    targ_lbls = ["Noise", "Blur", "Contr.", "Fog", "IN-R", "Sket.", "IN-A"]
    mat = np.zeros((len(pred_keys), len(targs)))
    qmat = np.ones_like(mat)
    for i, pk in enumerate(pred_keys):
        for j, tg in enumerate(targs):
            d = t["partial_id"].get(pk, {}).get(tg, {})
            mat[i, j] = d.get("r", np.nan)
            qmat[i, j] = d.get("q_fdr_matrix", d.get("p", 1.0))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.75, vmax=0.75, aspect="auto")
    for i in range(len(pred_keys)):
        for j in range(len(targs)):
            if np.isfinite(mat[i, j]):
                st = "***" if qmat[i, j] < 0.001 else "**" if qmat[i, j] < 0.01 else "*" if qmat[i, j] < 0.05 else ""
                col = "white" if abs(mat[i, j]) > 0.44 else "black"
                ax.text(j, i, f"{mat[i, j]:+.2f}{st}", ha="center", va="center", fontsize=6.4, color=col)
    ax.set_xticks(range(len(targs)))
    ax.set_xticklabels(targ_lbls, rotation=18)
    ax.set_yticks(range(len(pred_keys)))
    ax.set_yticklabels(pred_lbls, fontsize=7.5)
    ax.set_title("C. Partial $r$ | IN-1K (* Matrix BH-FDR)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025)
    fig.tight_layout()
    save(fig, "fig3_pillar2_timm")


# ----------------------------------------------------------------------------------------
# Fig 4: Pillar 2B Fixed-Architecture ResNet-50 Zoo + 1-df Delta R^2 + Basis Invariance
# ----------------------------------------------------------------------------------------
def fig4_pillar2_r50_basis(summary):
    p2 = summary.get("pillar2", {})
    r50 = p2.get("r50", {})
    rows = [r for r in r50.get("rows", []) if np.isfinite(r.get("in", np.nan)) and np.isfinite(r.get("inc_full", np.nan))]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.65))

    # Panel A: Fixed-arch R50 residualized scatter (highlighting SSL linear probes vs Supervised/Aug vs Adv)
    ax = axes[0]
    if len(rows) >= 6:
        in_v = np.array([r["in"] for r in rows])
        ek = np.array([r["E_kills"] for r in rows])
        ic = np.array([r["inc_full"] for r in rows])
        rx = residualize(ek, in_v)
        ry = residualize(ic, in_v)
        ssl_set = {"resnet50_dino", "resnet50_swav", "resnet50_moco_v3_1000ep"}
        is_ssl = np.array([r["model"] in ssl_set for r in rows])
        is_adv = np.array([any(k in r["model"] for k in ("robust_", "fast_at", "free_at")) for r in rows])
        is_sup = ~(is_ssl | is_adv)
        ax.scatter(rx[is_sup], ry[is_sup], color=PAL["set"], s=46, alpha=0.90, edgecolors="white", lw=0.6, label="Supervised / Aug.")
        ax.scatter(rx[is_adv], ry[is_adv], color=PAL["noise"], marker="^", s=46, alpha=0.90, edgecolors="white", lw=0.6, label="Adversarial $\\ell_p$")
        ax.scatter(rx[is_ssl], ry[is_ssl], color=PAL["red"], marker="s", s=48, alpha=0.92, edgecolors="white", lw=0.6, label="SSL Linear Probe")
        slope, intercept = np.polyfit(rx, ry, 1)
        xs = np.linspace(rx.min(), rx.max(), 100)
        ax.plot(xs, slope * xs + intercept, color="#222222", lw=1.6)
        st = r50["partial_id"]["E_kills"]["inc_full"]
        sub_ex = r50.get("subgroups", {}).get("excl_ssl_linear_probes", {}).get("E_band_inc19", {})
        r_ex = sub_ex.get("r", float("nan"))
        ax.text(0.03, 0.96,
                f"All $N={len(rows)}$: $r={st['r']:+.2f}$ ($p={st['p']:.4f}$)\nExcl. SSL ($N=26$): $r={r_ex:+.2f}$",
                transform=ax.transAxes, va="top", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#cccccc", alpha=0.92))
        notable = {
            "resnet50_deepaugment_augmix": ("DeepAug+AM", (-64, -2)),
            "resnet50_augmix_180ep": ("AugMix", (5, 2)),
            "resnet50_pixmix_180ep": ("PixMix", (-22, -14)),
            "resnet50_prime": ("PRIME", (5, 4)),
            "resnet50_trained_on_SIN": ("SIN", (-18, 6)),
            "tv_resnet50": ("TV-ERM", (5, -4)),
            "resnet50_moco_v3_1000ep": ("MoCo-v3", (-44, 5)),
            "resnet50_dino": ("DINO", (5, -5)),
        }
        for i, r in enumerate(rows):
            if r["model"] in notable:
                txt, (dx, dy) = notable[r["model"]]
                ax.annotate(txt, (rx[i], ry[i]), xytext=(dx, dy),
                            textcoords="offset points", fontsize=6.6, alpha=0.92)
        ax.set_ylim(ry.min() - 1.2, ry.max() + 2.0)
        ax.set_xlabel("Primary Elasticity $E_{\\mathrm{band}}$ (ID-residualized)")
        ax.set_ylabel("Full 19-Corr. IN-C Acc. (%, ID-resid.)")
        ax.set_title("A. Fixed ResNet-50 Zoo ($E_{\\mathrm{band}}$)")
        ax.legend(loc="lower right", fontsize=6.7, frameon=True, framealpha=0.92)
    else:
        ax.text(0.5, 0.5, f"R50 zoo N={len(rows)}", ha="center", va="center")

    # Panel B: Fair 1-df Hierarchical Delta R^2 over ID accuracy (+Shape [1-df] vs +E_band [1-df])
    ax = axes[1]
    t_h = p2.get("timm", {}).get("hierarchical", {})
    r_h = r50.get("hierarchical", {})
    bars_lbl, d_sh, d_el, d_inc = [], [], [], []
    for lbl, hdict, tg in [
        ("timm\nIN-C", t_h, "inc_mean"),
        ("timm\nNon-Noise", t_h, "non_noise_ood"),
        ("timm\nIN-R", t_h, "r"),
        ("R50 Zoo\nIN-C(19)", r_h, "inc_full"),
        ("R50 Zoo\nNon-Noise", r_h, "non_noise_ood"),
        ("R50 Zoo\nWeather", r_h, "inc_gav_weather"),
    ]:
        if tg in hdict:
            bars_lbl.append(lbl)
            d_sh.append(max(0, hdict[tg]["id_plus_shape"]["delta_r2"]) * 100)
            d_el.append(max(0, hdict[tg]["id_plus_Ekills"]["delta_r2"]) * 100)
            d_inc.append(max(0, hdict[tg]["id_shape_plus_Ekills"]["delta_r2"]) * 100)
    if bars_lbl:
        x = np.arange(len(bars_lbl))
        w = 0.25
        ax.bar(x - w, d_sh, w, color=PAL["noise"], label="+Shape (1 df)")
        ax.bar(x, d_el, w, color=PAL["set"], label="+$E_{\\mathrm{band}}$ (1 df)")
        ax.bar(x + w, d_inc, w, color=PAL["band"], label="+$E_{\\mathrm{band}}$ | ID+Shape")
        ax.set_xticks(x)
        ax.set_xticklabels(bars_lbl, fontsize=6.9)
        ax.set_ylim(0, max(max(d_sh), max(d_el)) + 13)
        ax.set_ylabel("Explained OOD Variance $\\Delta R^2$ (%)")
        ax.set_title("B. 1-df Incremental Variance ($\\Delta R^2$)")
        ax.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.92)

    # Panel C: Basis Invariance (FFT vs Haar on ImageNet)
    ax = axes[2]
    hd = ROOT / "results" / "imagenet" / "timm_haar"
    td = ROOT / "results" / "imagenet" / "timm"
    if hd.exists():
        xf, yh = [], []
        for f in sorted(hd.glob("*.json")):
            tf = td / f.name
            if tf.exists():
                df = json.load(open(tf))
                dh = json.load(open(f))
                xf.append(np.mean([df["elasticity"][f"kill{b}"] for b in range(6)]))
                yh.append(np.mean([dh["elasticity"][f"kill{b}"] for b in range(6)]))
        if len(xf) >= 4:
            xf, yh = np.array(xf), np.array(yh)
            rp, _ = stats.pearsonr(xf, yh)
            rs, _ = stats.spearmanr(xf, yh)
            ax.scatter(xf, yh, color=PAL["set"], s=42, edgecolors="white", lw=0.6)
            slope, intercept = np.polyfit(xf, yh, 1)
            xs = np.linspace(xf.min(), xf.max(), 50)
            ax.plot(xs, slope * xs + intercept, color="#222222", lw=1.5)
            ax.text(0.05, 0.92, f"Pearson $r = {rp:.3f}$\nSpearman $\\rho = {rs:.3f}$\n($N={len(xf)}$ models)",
                    transform=ax.transAxes, va="top", fontsize=8.0,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9))
            ax.set_xlabel("FFT Octave-Band Elasticity $E_{\\mathrm{band}}^{\\mathrm{FFT}}$")
            ax.set_ylabel("Haar Wavelet Elasticity $E_{\\mathrm{band}}^{\\mathrm{Haar}}$")
            ax.set_title("C. Basis Invariance (FFT vs. Haar)")
    fig.tight_layout()
    save(fig, "fig4_pillar2_r50_and_basis")


# ----------------------------------------------------------------------------------------
# Fig 5: Pillar 3 Causal Intervention on CIFAR-10 / 10-C (WRN-40-2 + Frequency Baselines)
# ----------------------------------------------------------------------------------------
def fig5_pillar3_cifar(summary):
    p3 = summary.get("pillar3", {})
    grp = p3.get("grouped", {})
    if not grp:
        return
    has_wrn = "wrn40_2__erm-e100__ep100" in grp
    base_arch = "wrn40_2" if has_wrn else "cnn"
    ep_tag = "100" if has_wrn else sorted([k for k in grp if k.startswith("cnn__erm") and "__ep" in k],
                                          key=lambda s: int(s.split("__ep")[1]))[-1].split("__ep")[1]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.65))

    # Panel A: External OOD Benchmark (CIFAR-10-C 15-corr) on WRN-40-2 (or PreAct-RN18) across frequency & spatial baselines
    ax = axes[0]
    bar_regs = ["erm", "noise", "afa", "apr", "augmix", "band", "set", "augmix_band"]
    b_lbls, b_vals, b_sds, b_cols = [], [], [], []
    for r in bar_regs:
        k = f"{base_arch}__{r}-e{ep_tag}__ep{ep_tag}"
        if k in grp and "c10c_15" in grp[k]:
            b_lbls.append(REGIME_LABEL[r])
            b_vals.append(grp[k]["c10c_15"]["mean"])
            b_sds.append(grp[k]["c10c_15"]["sd"])
            b_cols.append(PAL[r])
    if b_lbls:
        x = np.arange(len(b_lbls))
        ax.bar(x, b_vals, 0.62, yerr=b_sds, capsize=2.5, color=b_cols, edgecolor="white", lw=0.6)
        for i, v in enumerate(b_vals):
            ax.text(x[i], v + max(b_sds[i], 0.4) + 0.8, f"{v:.1f}", ha="center", fontsize=6.7)
        ax.set_xticks(x)
        ax.set_xticklabels(b_lbls, rotation=26, ha="right", fontsize=7.3)
        ax.set_ylim(55, 98)
        ax.set_ylabel("External CIFAR-10-C Acc. (15 corr., %)")
        arch_title = "WRN-40-2 (100ep)" if has_wrn else f"ResNet-18 ({ep_tag}ep)"
        ax.set_title(f"A. External CIFAR-10-C ({arch_title})")

    # Panel B: Matched-Mechanism Spectral-Cut Check (Fine-Cut vs Coarse-Cut)
    ax = axes[1]
    regs_scatter = ["erm", "noise", "afa", "apr", "augmix", "band", "set"]
    offsets = {
        "erm": (6, 4),
        "noise": (6, -4),
        "afa": (6, 4),
        "apr": (8, -2),
        "augmix": (6, 4),
        "band": (-50, 9),
        "set": (-28, -16),
    }
    for reg in regs_scatter:
        k = f"{base_arch}__{reg}-e{ep_tag}__ep{ep_tag}"
        if k not in grp:
            continue
        g = grp[k]
        if "acc_finecut" not in g or "acc_coarsecut" not in g:
            continue
        nx, ny = g["acc_finecut"]["mean"], g["acc_coarsecut"]["mean"]
        ex, ey = g["acc_finecut"]["sd"], g["acc_coarsecut"]["sd"]
        mk = "D" if reg in ("band", "set") else "o"
        sz = 72 if reg in ("set", "band") else 48
        ax.errorbar([nx], [ny], xerr=[ex], yerr=[ey], fmt=mk, color=PAL[reg],
                    markersize=math.sqrt(sz), capsize=2.5, lw=1.3, zorder=5 if reg in ("set", "band") else 3)
        ax.annotate(REGIME_LABEL[reg], (nx, ny), xytext=offsets.get(reg, (6, 4)),
                    textcoords="offset points", fontsize=7.1, color=PAL[reg],
                    fontweight="bold" if reg in ("set", "band") else "normal")
    ax.set_xlim(5, 97)
    ax.set_ylim(24, 102)
    ax.set_xlabel("Fine-Cut Accuracy (Kill Bands 1–2, %)")
    ax.set_ylabel("Coarse-Cut Accuracy (Kill Bands 3–4, %)")
    ax.set_title("B. Mechanism Check: Fine vs. Coarse Cut")

    # Panel C: Multi-Architecture External CIFAR-10-C Gain (WRN-40-2, ResNet-18, ViT, Mixer, SSM)
    ax = axes[2]
    def _find_ep(a):
        ks = [k for k in grp if k.startswith(f"{a}__erm-e")]
        if not ks:
            return None
        return sorted(ks, key=lambda s: int(s.split("__ep")[1]))[-1].split("__ep")[1]
    cand_archs = [("wrn40_2", "WRN-40-2"), ("cnn", "RN-18"), ("vit", "ViT"), ("mixer", "Mixer"), ("ssm", "SSM")]
    archs = [(a, f"e{_find_ep(a)}", _find_ep(a), lbl) for a, lbl in cand_archs if _find_ep(a) is not None]
    a_lbls, v_erm, v_noise, v_band, v_set = [], [], [], [], []
    for a, tg, ep, lbl in archs:
        ke = f"{a}__erm-{tg}__ep{ep}"
        kn = f"{a}__noise-{tg}__ep{ep}"
        kb = f"{a}__band-{tg}__ep{ep}"
        ks = f"{a}__set-{tg}__ep{ep}"
        if ke in grp and kb in grp and ks in grp and "c10c_15" in grp[ke]:
            a_lbls.append(lbl)
            v_erm.append(grp[ke]["c10c_15"]["mean"])
            v_noise.append(grp[kn]["c10c_15"]["mean"] if kn in grp else np.nan)
            v_band.append(grp[kb]["c10c_15"]["mean"])
            v_set.append(grp[ks]["c10c_15"]["mean"])
    if a_lbls:
        x = np.arange(len(a_lbls))
        w = 0.20
        ax.bar(x - 1.5 * w, v_erm, w, color=PAL["erm"], label="ERM")
        ax.bar(x - 0.5 * w, v_noise, w, color=PAL["noise"], label="Noise Aug")
        ax.bar(x + 0.5 * w, v_band, w, color=PAL["band"], label="Band-CE ($\\lambda=0$)")
        ax.bar(x + 1.5 * w, v_set, w, color=PAL["set"], label="SET ($\\lambda>0$)")
        for i in range(len(a_lbls)):
            delta = v_band[i] - v_erm[i]
            ax.text(x[i] + 0.5 * w, v_band[i] + 1.1, f"+{delta:.1f}", ha="center", fontsize=6.6, fontweight="bold", color=PAL["band"])
        ax.set_xticks(x)
        ax.set_xticklabels(a_lbls, fontsize=7.5)
        ax.set_ylabel("External CIFAR-10-C Acc. (%)")
        ax.set_ylim(45, max(max(v_band), max(v_noise)) + 11)
        ax.set_title("C. External CIFAR-10-C Across Architectures")
        ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.7, ncol=2)

    fig.tight_layout()
    save(fig, "fig5_pillar3_causal_cifar")


# ----------------------------------------------------------------------------------------
# Fig 6: Continuous Elasticity Deformation Curves + SET Mechanism & Basis Ablations
# ----------------------------------------------------------------------------------------
def fig6_curves_and_ablations(summary):
    ed = ROOT / "results" / "cifar_extra"
    p3 = summary.get("pillar3", {}).get("grouped", {})
    if not ed.exists():
        return
    # Locate main CNN epoch tag
    cands = sorted(ed.glob("cnn-set-e*-s0.json"))
    if not cands:
        return
    ep = cands[-1].stem.split("-e")[1].split("-")[0]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.5))

    # Panel A & B: Continuous deformation curves (finecut & coarsecut)
    for pi, (cond, title) in enumerate([("finecut", "A. Progressive Fine-Band Noise ($\\gamma$)"),
                                        ("coarsecut", "B. Progressive Coarse-Band Noise ($\\gamma$)")]):
        ax = axes[pi]
        for reg in ("erm", "noise", "gradfocus", "band", "set"):
            fp = ed / f"cnn-{reg}-e{ep}-s0.json"
            if not fp.exists():
                continue
            d = json.load(open(fp))
            gs = [pt["gamma"] for pt in d["curve"][cond]]
            mus = [pt["mu_int"] for pt in d["curve"][cond]]
            accs = [pt["acc"] * 100 for pt in d["curve"][cond]]
            ax.plot(gs, mus, "-o", color=PAL[reg], lw=2.0 if reg == "set" else 1.5, ms=4, label=REGIME_LABEL[reg])
        ax.set_xlabel("Band Noise Amplitude $\\gamma$")
        ax.set_ylabel("Mean Interventional Focus $\\mu(\\gamma)$")
        ax.set_title(title)
        if pi == 0:
            ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=7.4)

    # Panel C: Ablations (FFT vs Haar cross-basis transfer + p_comp + lam)
    ax = axes[2]
    abl_specs = [
        (f"cnn__erm-e{ep}__ep{ep}", "ERM"),
        (f"cnn__band-e{ep}__ep{ep}", "Band\n($\\lambda=0$)"),
        (f"cnn__set-e{ep}-nocomp__ep{ep}", "SET\n($p_c=0$)"),
        (f"cnn__set-e{ep}-lam2__ep{ep}", "SET\n($\\lambda=2$)"),
        (f"cnn__set-e{ep}__ep{ep}", "SET\n($\\lambda=6$)"),
        (f"cnn__set-e{ep}-lam12__ep{ep}", "SET\n($\\lambda=12$)"),
        (f"cnn__set-e{ep}-haar__ep{ep}", "SET\n(Haar)"),
    ]
    lbls, c10c_v, kap_fft, kap_haar = [], [], [], []
    for k, lb in abl_specs:
        if k in p3 and "c10c_15" in p3[k]:
            lbls.append(lb)
            c10c_v.append(p3[k]["c10c_15"]["mean"])
            kap_fft.append(p3[k]["kappa_int"]["mean"] * 100)
            kap_haar.append(p3[k].get("kappa_haar", {}).get("mean", np.nan) * 100)
    if lbls:
        x = np.arange(len(lbls))
        ax.bar(x - 0.18, c10c_v, 0.34, color=PAL["set"], label="CIFAR-10-C Acc (%)")
        ax.bar(x + 0.18, kap_haar, 0.34, color=PAL["band"], label="Haar $\\kappa_{\\mathrm{int}} \\times 100$")
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=7.0)
        ax.set_ylim(-8, 98)
        ax.set_ylabel("Score / Accuracy (%)")
        ax.set_title("C. SET Ablations & Cross-Basis Transfer")
        ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.2, ncol=2)

    fig.tight_layout()
    save(fig, "fig6_elasticity_curves_and_ablations")


# ----------------------------------------------------------------------------------------
# Fig 7: Pillar 4 LLM Context-Span Elasticity (with Non-Tautological OOD Distractor Test)
# ----------------------------------------------------------------------------------------
def fig7_llm(summary):
    p4 = summary.get("pillar4", {})
    if not p4:
        return
    order = ["smollm2-135m", "qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b"]
    nice = {"smollm2-135m": "SmolLM2-135M", "qwen2.5-0.5b": "Qwen2.5-0.5B",
            "qwen2.5-1.5b": "Qwen2.5-1.5B", "qwen2.5-3b": "Qwen2.5-3B", "qwen2.5-7b": "Qwen2.5-7B"}
    models = [m for m in order if m in p4]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))

    # Panel A: Accuracy across distance bands s* = 1..4 at R=240
    ax = axes[0]
    cols_m = ["#009E73", "#0072B2", "#D55E00", "#CC79A7", "#E69F00"]
    for mi, m in enumerate(models):
        c = cols_m[mi % len(cols_m)]
        lb = nice.get(m, m)
        if "240" in p4[m]:
            xs = [1, 2, 3, 4]
            ys = [p4[m]["240"]["per_s"][str(s)]["acc"] * 100 for s in xs]
            ax.plot(xs, ys, "-s", color=c, lw=2.0, ms=5, label=lb)
    ax.axhline(25, color="#888888", ls=":", lw=0.9)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["1\n(Near)", "2\n(Mid-Near)", "3\n(Mid-Far)", "4\n(Far/Start)"])
    ax.set_ylabel("Clean Retrieval Accuracy (%)")
    ax.set_ylim(-14, 108)
    ax.set_title("A. Context-Span Retrieval ($R=240$)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=6.4, frameon=True, framealpha=0.94, ncol=2)

    # Panel B: Focus matrix p_s(s*) for strongest available model at R=240
    ax = axes[1]
    best_m = next((m for m in reversed(order) if m in p4), models[-1])
    max_R = str(max(int(k) for k in p4[best_m] if k.isdigit()))
    mat = np.array([p4[best_m][max_R]["per_s"][str(s)]["p_vec"] for s in (1, 2, 3, 4)])
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=0.85, aspect="auto")
    for i in range(4):
        for j in range(4):
            col = "white" if mat[i, j] > 0.45 else "black"
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8.2, color=col)
    ax.set_xticks(range(4)); ax.set_xticklabels(["1", "2", "3", "4"])
    ax.set_yticks(range(4)); ax.set_yticklabels(["$s^*=1$", "$s^*=2$", "$s^*=3$", "$s^*=4$"])
    ax.set_xlabel("Perturbed Context Span $s$")
    ax.set_ylabel("Ground-Truth Evidence Span $s^*$")
    ax.set_title(f"B. Lens Matrix $p_s(s^*)$ ({nice.get(best_m, best_m)}, $R={max_R}$)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # Panel C: Non-Tautological OOD Distractor Accuracy & Sample Failure AUROC (| Clean Correct = 1)
    ax = axes[2]
    has_dist = any("pooled_clean_correct" in p4[m] for m in models)
    if has_dist:
        x = np.arange(len(models))
        w = 0.26
        kap_v = [max(0.0, p4[m]["240"]["kappa"] * 100) for m in models]
        ood_v = [np.mean([p4[m][r].get("acc_dist", np.nan) for r in ("40", "120", "240")]) * 100 for m in models]
        aur_f = [
            (p4[m].get("pooled_clean_correct", {}).get("auroc_offrel_fail", {}).get("auroc", np.nan) * 100
             if p4[m].get("pooled_clean_correct", {}).get("n_dist_fail", 0) >= 10 else 0.0)
            for m in models
        ]
        ax.bar(x - w, kap_v, w, color=PAL["set"], label="$\\kappa(R=240) \\times 100$")
        ax.bar(x, ood_v, w, color=PAL["band"], label="OOD Distractor Acc. (%)")
        ax.bar(x + w, aur_f, w, color=PAL["red"], alpha=0.88, label="AUROC($1-p_{s^*}\\to$ Fail | Clean$\\checkmark$)")
        ax.axhline(50, color="#666666", ls=":", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([nice[m].replace("Qwen2.5-", "Q2.5-").replace("SmolLM2-", "Smol-") for m in models],
                           rotation=16, ha="right", fontsize=7.2)
        ax.set_ylim(0, 116)
        ax.set_ylabel("Score / Accuracy (%)")
        ax.set_title("C. Non-Tautological Distractor Stress Test")
        ax.legend(loc="upper left", fontsize=6.4, frameon=True, framealpha=0.94)
    else:
        for mi, m in enumerate(models):
            c = cols_m[mi % len(cols_m)]
            Rs = sorted(int(k) for k in p4[m] if k.isdigit())
            kaps = [p4[m][str(r)]["kappa"] for r in Rs]
            ax.plot(Rs, kaps, "-o", color=c, lw=2.0, ms=5, label=nice.get(m, m))
        ax.set_xlabel("Context Length $R$ (# records)")
        ax.set_ylabel("Tracking Gain $\\kappa$")
        ax.set_ylim(-0.06, 1.05)
        ax.set_title("C. Scale Tracking Gain $\\kappa(R)$")
        ax.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.94)

    fig.tight_layout()
    save(fig, "fig7_pillar4_llm")


# ----------------------------------------------------------------------------------------
# Fig 8: High-Resolution 224x224 Real ImageNet-20 (Official Hendrycks ImageNet-C + APR/AFA)
# ----------------------------------------------------------------------------------------
def fig8_imnet20(summary):
    im = summary.get("pillar3_imnet20", {})
    grp = im.get("grouped", {})
    if not grp:
        return
    cand_regs = [
        ("erm", "ERM", PAL["erm"]),
        ("noise", "Noise", PAL["noise"]),
        ("afa", "AFA", PAL["afa"]),
        ("apr", "APR-P", PAL["apr"]),
        ("augmix", "AugMix", PAL["augmix"]),
        ("band", "Band-CE", PAL["band"]),
        ("set", "SET", PAL["set"]),
        ("augmix_band", "AM+Band", PAL["augmix_band"]),
        ("augmix_set", "AM+SET", "#D55E00"),
    ]
    active = [(r, lb, c) for r, lb, c in cand_regs if f"resnet50__{r}" in grp or f"deit_small__{r}" in grp]
    regs = [x[0] for x in active]
    lbls = [x[1] for x in active]
    cols = [x[2] for x in active]

    use_inc15 = any("inc15_mean" in grp.get(f"resnet50__{r}", {}) for r in regs)
    m_key = "inc15_mean" if use_inc15 else "corr_mean"
    b_key = "inc15_blur" if use_inc15 else "corr_blur"

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.75))

    # Panel A: Official 15-Corruption Hendrycks ImageNet-C Mean Accuracy (External OOD)
    ax = axes[0]
    x = np.arange(len(regs))
    w = 0.37
    r50_m = [grp.get(f"resnet50__{r}", {}).get(m_key, {}).get("mean", 0) for r in regs]
    r50_s = [grp.get(f"resnet50__{r}", {}).get(m_key, {}).get("sd", 0) for r in regs]
    dt_m = [grp.get(f"deit_small__{r}", {}).get(m_key, {}).get("mean", 0) for r in regs]
    dt_s = [grp.get(f"deit_small__{r}", {}).get(m_key, {}).get("sd", 0) for r in regs]
    ax.bar(x - w / 2, r50_m, w, yerr=r50_s, capsize=2.0, color=PAL["set"], label="ResNet-50")
    ax.bar(x + w / 2, dt_m, w, yerr=dt_s, capsize=2.0, color=PAL["red"], alpha=0.88, label="DeiT-Small")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, rotation=28, ha="right", fontsize=7.1)
    ax.set_ylim(45, 99)
    ax.set_ylabel("Official ImageNet-C Acc. (15 corr., %)" if use_inc15 else "224x224 Corr. Acc. (%)")
    ax.set_title("A. External Official ImageNet-C ($224\\times 224$)")
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.94, ncol=2)

    # Panel B: Official ImageNet-C Blur Family (4 Blurs: Defocus, Glass, Motion, Zoom)
    ax = axes[1]
    r50_b = [grp.get(f"resnet50__{r}", {}).get(b_key, {}).get("mean", 0) for r in regs]
    r50_e = [grp.get(f"resnet50__{r}", {}).get(b_key, {}).get("sd", 0) for r in regs]
    dt_b = [grp.get(f"deit_small__{r}", {}).get(b_key, {}).get("mean", 0) for r in regs]
    dt_e = [grp.get(f"deit_small__{r}", {}).get(b_key, {}).get("sd", 0) for r in regs]
    ax.bar(x - w / 2, r50_b, w, yerr=r50_e, capsize=2.0, color=PAL["set"], label="ResNet-50 Blur")
    ax.bar(x + w / 2, dt_b, w, yerr=dt_e, capsize=2.0, color=PAL["red"], alpha=0.88, label="DeiT-Small Blur")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, rotation=28, ha="right", fontsize=7.1)
    ax.set_ylim(30, 99)
    ax.set_ylabel("ImageNet-C Blur Family Acc. (%)")
    ax.set_title("B. Official ImageNet-C Blur Family")
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.94, ncol=2)

    # Panel C: S=6 Mechanism Check & Zero-Shot Haar Transfer at 224x224
    ax = axes[2]
    r50_kf = [grp.get(f"resnet50__{r}", {}).get("kappa_fft", {}).get("mean", 0) for r in regs]
    dt_kf = [grp.get(f"deit_small__{r}", {}).get("kappa_fft", {}).get("mean", 0) for r in regs]
    dt_kh = [grp.get(f"deit_small__{r}", {}).get("kappa_haar", {}).get("mean", 0) for r in regs]
    w3 = 0.26
    ax.bar(x - w3, r50_kf, w3, color=PAL["set"], label="ResNet-50 $\\kappa_{\\mathrm{FFT}}$")
    ax.bar(x, dt_kf, w3, color=PAL["red"], alpha=0.88, label="DeiT-Small $\\kappa_{\\mathrm{FFT}}$")
    ax.bar(x + w3, dt_kh, w3, color=PAL["band"], label="DeiT-Small $\\kappa_{\\mathrm{Haar}}$ (0-shot)")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, rotation=28, ha="right", fontsize=7.1)
    ax.set_ylim(-0.02, 0.58)
    ax.set_ylabel("Interventional Tracking Gain $\\kappa$")
    ax.set_title("C. $S=6$ Mechanism & Zero-Shot Haar Transfer")
    ax.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.94)

    fig.tight_layout()
    save(fig, "fig8_imnet20_highres")


def main():
    summary = json.load(open(ROOT / "results" / "summary_all.json"))
    fig1_theory()
    fig2_pillar1(summary)
    fig3_pillar2_timm(summary)
    fig4_pillar2_r50_basis(summary)
    fig5_pillar3_cifar(summary)
    fig6_curves_and_ablations(summary)
    fig7_llm(summary)
    fig8_imnet20(summary)


if __name__ == "__main__":
    main()
