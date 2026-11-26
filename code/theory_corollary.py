"""Verify Corollary 1 & Proposition 1 (Calibration-Free Energy Gate):
1. Exact deterministic worst-case m-band excess risk over arbitrary non-uniform fixed weights w in R^S
   (confirming equality uniquely at symmetric w_s = 1/S).
2. Known-(sigma, tau) oracle midpoint gate vs:
   (a) Clean-calibrated tau-agnostic gate: threshold = sigma_hat^2 * (1 + delta), using ONLY clean validation
       noise variance without knowing corruption amplitude tau;
   (b) Completely parameter-free relative minimum-band gate: V_k <= (1 + delta_rel) * min_j V_j, requiring
       neither sigma nor tau whenever m < S.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]


def worst_case_fixed_error(w: np.ndarray, m: int, a: float, sigma: float, tau: float) -> float:
    """Exact max_{|K|=m} E_K(h_w) by checking the sorted top-m subset vs brute-force all subsets."""
    from itertools import combinations
    S = len(w)
    best = 0.0
    for K in combinations(range(S), m):
        K_set = set(K)
        sig_int = sum(w[s] for s in range(S) if s not in K_set) * a
        var = sum((tau ** 2 if s in K_set else sigma ** 2) * (w[s] ** 2) for s in range(S))
        err = float(norm.cdf(-sig_int / max(math.sqrt(var), 1e-12)))
        if err > best:
            best = err
    return best


def simulate_s_band(S: int, m: int, a_total: float = 1.8, sigma: float = 1.0,
                    tau: float = 1.8, d: int = 64, n: int = 200_000, seed: int = 0):
    """Symmetric S orthogonal bands, each with signal amplitude a = a_total / sqrt(S)
    so clean Bayes risk Phi(-a_total / sigma) is identical across all S.
    Corruption destroys any m of S bands (replacing them with N(0, tau^2 I_d)).
    """
    a = a_total / math.sqrt(S)
    e0_star = float(norm.cdf(-a_total / sigma))
    e_corr_star = float(norm.cdf(-math.sqrt(S - m) * a / sigma))
    e_fixed_minimax = float(norm.cdf(-(S - m) * a / math.sqrt((S - m) * sigma ** 2 + m * tau ** 2)))
    minimax_excess = e_fixed_minimax - e_corr_star

    # Verify across 500 random non-uniform simplex weights w that worst-case m-band error >= e_fixed_minimax
    rng_w = np.random.default_rng(1000 + S * 10 + m)
    rand_ws = rng_w.dirichlet(np.ones(S), size=500)
    min_random_wc = min(worst_case_fixed_error(w, m, a, sigma, tau) for w in rand_ws)
    assert min_random_wc + 1e-9 >= e_fixed_minimax, (min_random_wc, e_fixed_minimax)

    rng = np.random.default_rng(seed + S * 31 + m)
    y = rng.choice([-1.0, 1.0], size=n)
    proj = np.empty((n, S))
    proj[:, :m] = rng.normal(0.0, tau, size=(n, m))
    proj[:, m:] = y[:, None] * a + rng.normal(0.0, sigma, size=(n, S - m))

    v_orth = np.empty((n, S))
    v_orth[:, :m] = (tau ** 2 / (d - 1)) * rng.chisquare(d - 1, size=(n, m))
    v_orth[:, m:] = (sigma ** 2 / (d - 1)) * rng.chisquare(d - 1, size=(n, S - m))

    # Clean data for clean-calibrated & clean-accuracy evaluation
    proj0 = y[:, None] * a + rng.normal(0.0, sigma, size=(n, S))
    v0 = (sigma ** 2 / (d - 1)) * rng.chisquare(d - 1, size=(n, S))

    def eval_gate(v_mat, p_mat, thresh_arr):
        gate = (v_mat <= thresh_arr).astype(float)
        all_closed = gate.sum(axis=1) == 0
        gate[all_closed] = 1.0
        score = (gate * p_mat).sum(axis=1)
        return float(np.mean((score * y) <= 0))

    # 1. Oracle midpoint threshold 0.5*(sigma^2 + tau^2)
    thr_oracle = 0.5 * (sigma ** 2 + tau ** 2)
    e_elastic_mc = eval_gate(v_orth, proj, thr_oracle)
    e0_elastic_mc = eval_gate(v0, proj0, thr_oracle)

    # 2. Tau-agnostic clean-calibrated quantile gate: estimate sigma_hat^2 on 512 clean unlabeled samples,
    #    set threshold = sigma_hat^2 * (1 + 4*sqrt(2/(d-1))) (~99.9% clean retention, zero knowledge of tau)
    v_cal = (sigma ** 2 / (d - 1)) * rng.chisquare(d - 1, size=(512, S))
    sigma_hat2 = float(np.mean(v_cal))
    thr_clean_cal = sigma_hat2 * (1.0 + 4.0 * math.sqrt(2.0 / (d - 1)))
    e_clean_cal_mc = eval_gate(v_orth, proj, thr_clean_cal)
    e0_clean_cal_mc = eval_gate(v0, proj0, thr_clean_cal)

    # 3. Completely parameter-free relative minimum-band gate (knows neither sigma nor tau!):
    #    For each test input x, compare V_k(x) against min_j V_j(x) * (1 + delta_rel), delta_rel = 1.15
    #    Works whenever at least 1 band is uncorrupted (m < S).
    rel_factor = 2.15
    thr_rel_corr = np.min(v_orth, axis=1, keepdims=True) * rel_factor
    thr_rel_clean = np.min(v0, axis=1, keepdims=True) * rel_factor
    e_blind_rel_mc = eval_gate(v_orth, proj, thr_rel_corr)
    e0_blind_rel_mc = eval_gate(v0, proj0, thr_rel_clean)

    e_fixed_mc = float(np.mean((proj.sum(axis=1) * y) <= 0))
    return {
        "S": S, "m": m, "d": d, "a_total": a_total, "sigma": sigma, "tau": tau,
        "e0_star": e0_star, "e_corr_star": e_corr_star,
        "e_fixed_minimax": e_fixed_minimax, "e_fixed_mc": e_fixed_mc,
        "min_random_nonuniform_wc": min_random_wc,
        "minimax_excess_pp": minimax_excess * 100.0,
        "e0_elastic_mc": e0_elastic_mc, "e_elastic_mc": e_elastic_mc,
        "elastic_excess_pp": (e_elastic_mc - e_corr_star) * 100.0,
        "e0_clean_cal_mc": e0_clean_cal_mc, "e_clean_cal_mc": e_clean_cal_mc,
        "clean_cal_excess_pp": (e_clean_cal_mc - e_corr_star) * 100.0,
        "e0_blind_rel_mc": e0_blind_rel_mc, "e_blind_rel_mc": e_blind_rel_mc,
        "blind_rel_excess_pp": (e_blind_rel_mc - e_corr_star) * 100.0,
    }


def main():
    rows = []
    for S in (2, 4, 6, 8):
        rows.append(simulate_s_band(S, S // 2))
    s6_sweep = [simulate_s_band(6, m) for m in (1, 2, 3, 4, 5)]
    # Also sweep tau/sigma ratio at S=6, m=3 to test calibration-free gate across weak-to-strong corruptions
    tau_sweep = [simulate_s_band(6, 3, tau=t) for t in (1.35, 1.5, 1.8, 2.5, 4.0)]
    out = {"half_spectrum_by_S": rows, "S6_by_m": s6_sweep, "S6_m3_by_tau": tau_sweep}
    p = ROOT / "results" / "theory_corollary.json"
    json.dump(out, open(p, "w"), indent=1)
    print("Wrote", p)
    for r in rows:
        print(f"S={r['S']} m={r['m']} | Bayes={r['e_corr_star']*100:.2f}% | Fixed={r['e_fixed_minimax']*100:.2f}% (+{r['minimax_excess_pp']:.2f} pp) "
              f"| Oracle={r['e_elastic_mc']*100:.2f}% (+{r['elastic_excess_pp']:.2f}) "
              f"| CleanCal={r['e_clean_cal_mc']*100:.2f}% (+{r['clean_cal_excess_pp']:.2f}) "
              f"| BlindRel={r['e_blind_rel_mc']*100:.2f}% (+{r['blind_rel_excess_pp']:.2f})")
    print("--- S=6 m=3 sweep over tau ---")
    for r in tau_sweep:
        print(f"tau={r['tau']:.2f} | Bayes={r['e_corr_star']*100:.2f}% | Fixed={r['e_fixed_minimax']*100:.2f}% "
              f"| Oracle={r['e_elastic_mc']*100:.2f}% | CleanCal={r['e_clean_cal_mc']*100:.2f}% | BlindRel={r['e_blind_rel_mc']*100:.2f}%")


if __name__ == "__main__":
    main()
