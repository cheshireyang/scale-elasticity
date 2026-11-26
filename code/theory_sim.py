"""Numerical check of the fixed-focus trade-off (Theorem 3) in the two-band Gaussian model.

Fixed lenses h_theta(x) = sign(cos(theta) <e1,x1> + sin(theta) <e2,x2>) trace a Pareto frontier of
(err under D1, err under D2).  An elastic classifier that detects the destroyed band from band energy
reaches the per-condition Bayes errors.  Results -> results/theory_sim.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]


def analytic(theta, a1, a2, sigma, tau):
    c, s = np.cos(theta), np.sin(theta)
    e0 = norm.cdf(-(a1 * c + a2 * s) / sigma)
    e1 = norm.cdf(-a2 * s / np.sqrt(tau ** 2 * c ** 2 + sigma ** 2 * s ** 2))  # band 1 destroyed
    e2 = norm.cdf(-a1 * c / np.sqrt(sigma ** 2 * c ** 2 + tau ** 2 * s ** 2))  # band 2 destroyed
    return e0, e1, e2


def simulate(n=200_000, d=64, a1=1.5, a2=1.0, sigma=1.0, tau=1.6, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.choice([-1, 1], n)
    e1 = np.zeros(d); e1[0] = 1
    e2 = np.zeros(d); e2[0] = 1

    def sample(cond):
        x1 = y[:, None] * a1 * e1 + sigma * rng.standard_normal((n, d))
        x2 = y[:, None] * a2 * e2 + sigma * rng.standard_normal((n, d))
        if cond == 1:
            x1 = tau * rng.standard_normal((n, d))
        if cond == 2:
            x2 = tau * rng.standard_normal((n, d))
        return x1, x2

    out = {"fixed": [], "elastic": {}}
    thetas = np.linspace(0, np.pi / 2, 61)
    data = {c: sample(c) for c in (0, 1, 2)}
    for th in thetas:
        errs = []
        for c in (0, 1, 2):
            x1, x2 = data[c]
            z = np.cos(th) * x1[:, 0] + np.sin(th) * x2[:, 0]
            errs.append(float(np.mean(np.sign(z) != y)))
        out["fixed"].append({"theta": float(th), "err": errs,
                             "analytic": [float(v) for v in analytic(th, a1, a2, sigma, tau)]})
    # elastic: detect destroyed band from per-band energy (chi-square test on coordinates 1..d-1)
    for c in (0, 1, 2):
        x1, x2 = data[c]
        v1 = (x1[:, 1:] ** 2).mean(1)
        v2 = (x2[:, 1:] ** 2).mean(1)
        thr = (sigma ** 2 + tau ** 2) / 2
        bad1, bad2 = v1 > thr, v2 > thr
        w1 = np.where(bad1, 0.0, a1 / sigma ** 2)
        w2 = np.where(bad2, 0.0, a2 / sigma ** 2)
        z = w1 * x1[:, 0] + w2 * x2[:, 0]
        out["elastic"][str(c)] = float(np.mean(np.sign(z + 1e-12) != y))
    out["bayes"] = {"0": float(norm.cdf(-np.sqrt(a1 ** 2 + a2 ** 2) / sigma)),
                    "1": float(norm.cdf(-a2 / sigma)), "2": float(norm.cdf(-a1 / sigma))}
    exc = [max(f["analytic"][1] - out["bayes"]["1"], f["analytic"][2] - out["bayes"]["2"]) for f in out["fixed"]]
    th_grid = np.linspace(0, np.pi / 2, 20001)
    ex_fine = [max(analytic(t, a1, a2, sigma, tau)[1] - out["bayes"]["1"],
                   analytic(t, a1, a2, sigma, tau)[2] - out["bayes"]["2"]) for t in th_grid]
    out["minimax_excess_fixed"] = float(np.min(ex_fine))
    out["minimax_theta"] = float(th_grid[int(np.argmin(ex_fine))])
    out["params"] = dict(n=n, d=d, a1=a1, a2=a2, sigma=sigma, tau=tau)
    return out


if __name__ == "__main__":
    res = simulate()
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(res, open(ROOT / "results" / "theory_sim.json", "w"), indent=1)
    mx = max(abs(f["err"][k] - f["analytic"][k]) for f in res["fixed"] for k in range(3))
    print("max |sim - analytic| =", round(mx, 4))
    print("bayes", res["bayes"], "elastic", res["elastic"])
    print("minimax excess of fixed lenses", round(res["minimax_excess_fixed"], 4), "at theta", round(res["minimax_theta"], 3))
