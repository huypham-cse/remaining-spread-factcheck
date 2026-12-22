"""Does the error-to-remaining ratio predict subtraction's recovery for real final-size forecasts?
Real forecasts that were not used to formulate the rule: gradient-boosted log-target (full and two-input), gradient-boosted
Poisson (raw counts), and SEISMIC-style final popularity. Settings: X (never displayed; all, reviews at 1-6 h, >= 6 h),
Twitter and Weibo (false subset and all cascades; matched clock). For each forecast and setting we record the ratio
median |V_hat - V| / max(R, 1) and recovery (J(V_hat - N) - J(V_hat)) / (1 - J(V_hat)) at each budget, the same
quantities as the injected-error test (diag_synth.py).
Usage: python observed_forecasts.py [--draws D]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
import argparse
import numpy as np
from common import learner, oracle_value, save, Timer, BUDGETS
from cascade_rev import setup, feats, DELAYS, TWO
from core import CFG
from seismic_rev import seismic_scores, Phi, S0


def cross(X, y, fold, seed, cols=slice(None), poisson=False):
    out = np.empty(len(y))
    for f in range(5):
        tr, te = fold != f, fold == f
        if poisson:
            out[te] = learner(seed, loss="poisson").fit(X[tr][:, cols], y[tr]).predict(X[te][:, cols])
        else:
            out[te] = np.expm1(learner(seed).fit(X[tr][:, cols], np.log1p(y[tr])).predict(X[te][:, cols]))
    return np.maximum(out, 0)


def record(rows, setting, forecasts, N, R, rng):
    tie = rng.permutation(len(R))
    for name, Vh in forecasts.items():
        ratio = float(np.median(np.abs(Vh - (N + R)) / np.maximum(R, 1)))
        err = np.abs(Vh - (N + R)) / np.maximum(R, 1)
        for q in BUDGETS:
            jv, jc = oracle_value(Vh, R, q, tie), oracle_value(Vh - N, R, q, tie)
            K = max(1, int(round(q * len(R)))); top = np.lexsort((tie, -(Vh - N)))[:3 * K]  # candidates near the conversion's selection
            rows.append({"setting": setting, "forecast": name, "budget": q, "ratio": ratio, "ratio_topk": float(np.median(err[top])), "recovery": float((jc - jv) / max(1 - jv, 1e-9))})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--draws", type=int, default=3); ap.add_argument("--seed", type=int, default=20261121); a = ap.parse_args()
    T = Timer(); rows = []
    for name in ("twitter", "weibo"):
        C, sc = setup(name, "C0"); H = 36 * 60 * sc; idx = np.arange(C.n)
        for d in range(a.draws):
            rng = np.random.default_rng([a.seed, d, len(name)]); tau = rng.choice(DELAYS, C.n) * sc
            X, N, _ = feats(C, idx, tau, 60 * sc); V = C.V.astype(float); R = V - N
            fold = rng.integers(0, 5, C.n)
            past = [C.times(i)[C.times(i) <= tau[i]] for i in idx]
            fc = {"GBT log": cross(X, V, fold, a.seed + d), "GBT log, two inputs": cross(X, V, fold, a.seed + d, TWO),
                  "GBT Poisson": cross(X, V, fold, a.seed + d, poisson=True), "SEISMIC-style": N + seismic_scores(past, tau, np.inf, S0 * sc)}
            for sub, m in (("false", C.labels == CFG["primary_label"]), ("all", np.ones(C.n, bool))):
                record(rows, f"{name}-{sub}", {k: v[m] for k, v in fc.items()}, N[m], R[m], rng)
        print(name, T(), flush=True)
    from x_rev import panel, draw_tau
    from x_experiment import to_bin, NB
    P = panel(); n = len(P.U); rng = np.random.default_rng([a.seed, 99])
    k = to_bin(draw_tau(P, rng, np.arange(n))); X, N, _, R = P.at(P.U, k); N, R = N.astype(float), R.astype(float); V = N + R
    fold = rng.integers(0, 5, n)
    inc = np.diff(P.cum0[P.U], axis=1).astype(float); mid = (np.arange(NB) + 0.5) * 15.0; t = k * 15.0; sinf = np.zeros(n)
    for i in range(n):  # bin counts act as event multiplicities at bin midpoints, as in seismic_rev.x_rep
        w = inc[i, :k[i]]
        if w.sum():
            ts = mid[:k[i]]; p = w.sum() / max((w * Phi(t[i] - ts, S0)).sum(), 1e-9); sinf[i] = p * (w * (1 - Phi(t[i] - ts, S0))).sum()
    fc = {"GBT log": cross(X, V, fold, a.seed), "GBT log, two inputs": cross(X, V, fold, a.seed, [1, 3]),
          "GBT Poisson": cross(X, V, fold, a.seed, poisson=True), "SEISMIC-style": N + sinf}
    age = k / 4.0
    for sub, m in (("x-all", np.ones(n, bool)), ("x-1-6h", (age >= 1) & (age < 6)), ("x-6h+", age >= 6)):
        record(rows, sub, {kk: v[m] for kk, v in fc.items()}, N[m], R[m], rng)
    print("x", T(), flush=True)
    # average draws per (setting, forecast, budget)
    keys = sorted({(r["setting"], r["forecast"], r["budget"]) for r in rows})
    agg = []
    for s_, f_, q_ in keys:
        z = [r for r in rows if (r["setting"], r["forecast"], r["budget"]) == (s_, f_, q_)]
        agg.append({"setting": s_, "forecast": f_, "budget": q_, "ratio": float(np.mean([r["ratio"] for r in z])), "ratio_topk": float(np.mean([r["ratio_topk"] for r in z])), "recovery": float(np.mean([r["recovery"] for r in z]))})
    assert all(np.isfinite(r["ratio"]) and np.isfinite(r["recovery"]) for r in agg)
    rk = lambda v: np.argsort(np.argsort(v)); ten = [r for r in agg if r["budget"] == 0.1]
    rho = float(np.corrcoef(rk([r["ratio"] for r in ten]), rk([r["recovery"] for r in ten]))[0, 1])
    rho_k = {str(q): float(np.corrcoef(rk([r["ratio_topk"] for r in agg if r["budget"] == q]), rk([r["recovery"] for r in agg if r["budget"] == q]))[0, 1]) for q in BUDGETS}
    rho_all = {str(q): float(np.corrcoef(rk([r["ratio"] for r in agg if r["budget"] == q]), rk([r["recovery"] for r in agg if r["budget"] == q]))[0, 1]) for q in BUDGETS}
    print("spearman by budget, median ratio", rho_all, "top-K ratio", rho_k)
    save("observed_forecasts.json", {"seed": a.seed, "draws": a.draws, "cells": agg, "spearman_10pct": rho, "spearman_topk_by_budget": rho_k, "spearman_median_by_budget": rho_all, "seconds": T()})
    for r in sorted(ten, key=lambda r: r["ratio"]):
        print(f"{r['setting']:14s} {r['forecast']:20s} ratio {r['ratio']:.2f} recovery {100 * r['recovery']:.0f}%")
    print("spearman", round(rho, 3))


if __name__ == "__main__":
    main()
