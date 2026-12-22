"""Controlled test of the error-to-remaining heuristic (independent of the settings it was formulated on).
For X, all Twitter and all Weibo cascades at matched decision ages, a terminal forecast with known error is built as
V_hat = V * exp(sigma * z), z ~ N(0, 1). For each noise level and budget we record the heuristic
median |V_hat - V| / max(R, 1) and the share of the terminal forecast's shortfall to the oracle that subtraction recovers,
(J(V_hat - N) - J(V_hat)) / (1 - J(V_hat)).
Usage: python diag_synth.py
"""
import numpy as np
from common import oracle_value, save, Timer, BUDGETS
from cascade_rev import setup, feats, DELAYS

SIGMAS = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0)
T = Timer(); seed = 20261119; pops = {}
for name in ("twitter", "weibo"):
    C, sc = setup(name, "C0"); rng = np.random.default_rng([seed, len(name)])
    tau = rng.choice(DELAYS, C.n) * sc; _, N, _ = feats(C, np.arange(C.n), tau, 60 * sc)
    pops[name] = (N, C.V - N); print(name, T(), flush=True)
from x_rev import panel, draw_tau
from x_experiment import to_bin
P = panel(); rng = np.random.default_rng([seed, 1]); k = to_bin(draw_tau(P, rng, np.arange(len(P.U)))); _, N, _, R = P.at(P.U, k)
pops["x"] = (N.astype(float), R.astype(float))

# error structures: iid multiplicative; error only on the unseen part; error shrinking as the cascade completes;
# regression-style shrinkage of log size toward the mean (as a log-target learner does)
STRUCTS = {
    "iid": lambda N, R, V, s, z: V * np.exp(s * z),
    "remaining": lambda N, R, V, s, z: N + R * np.exp(s * z),
    "agescaled": lambda N, R, V, s, z: V * np.exp(s * np.sqrt(R / np.maximum(V, 1)) * z),
    "shrink": lambda N, R, V, s, z: np.expm1(0.7 * np.log1p(V) + 0.3 * np.log1p(V).mean() + s * z),
}
rank = lambda a: np.argsort(np.argsort(a))
bins = [(0, .25), (.25, .5), (.5, .75), (.75, 1), (1, 1.5), (1.5, np.inf)]
for st, make in STRUCTS.items():
    cells = []
    for src, (N, R) in pops.items():
        V = N + R
        for s in SIGMAS:
            for d in range(3):
                rng = np.random.default_rng([seed, d, int(100 * s), len(src)]); Vh = make(N, R, V, s, rng.standard_normal(len(V)))
                ratio = float(np.median(np.abs(Vh - V) / np.maximum(R, 1))); tie = rng.permutation(len(V))
                for q in BUDGETS:
                    jv, jc = oracle_value(Vh, R, q, tie), oracle_value(Vh - N, R, q, tie)
                    cells.append({"source": src, "sigma": s, "draw": d, "budget": q, "ratio": ratio, "recovery": float((jc - jv) / max(1 - jv, 1e-9))})
    r, y = np.array([c["ratio"] for c in cells]), np.array([c["recovery"] for c in cells])
    assert np.all(np.isfinite(r)) and np.all(np.isfinite(y))
    by_bin = {f"{a}-{b}": {"n": int(((r >= a) & (r < b)).sum()), "median_recovery": float(np.median(y[(r >= a) & (r < b)])) if ((r >= a) & (r < b)).any() else None} for a, b in bins}
    rho = float(np.corrcoef(rank(r), rank(y))[0, 1])
    save("diag_synth.json" if st == "iid" else f"diag_synth_{st}.json", {"seed": seed, "structure": st, "sigmas": SIGMAS, "cells": cells, "spearman_all": rho, "by_ratio_bin": by_bin, "seconds": T()})
    print(st, "spearman", round(rho, 3), {k: (v["n"], None if v["median_recovery"] is None else round(v["median_recovery"], 2)) for k, v in by_bin.items()}, flush=True)
