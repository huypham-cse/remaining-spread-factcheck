"""When is subtracting observed reposts enough? (RQ2 follow-up)

If log V_hat = log V + e, then V_hat - N = R + V (exp(e) - 1): the error of the converted score relative to the
quantity it ranks scales with V / R, the inverse of the remaining share at review. Conversion should therefore
recover most of the target gap where much spread remains, and little where review comes late in the life cycle.

shares : per source x clock x subset cell, conversion fraction (conversion / target gap) against the true remaining
         share sum(R)/sum(V) and an observable proxy, the median of 1 - N / V_hat, computable before deciding.
allrefit: refit intervals (as cascade_rev refit) evaluated on ALL cascades, where the budget selects 214/466 items
         instead of 58/231.
Usage: python conversion_rev.py {shares|allrefit} [--n-draws D] [--n-boot B] [--jobs J]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse
import numpy as np
from joblib import Parallel, delayed
from common import oracle_value, pct, save, Timer, BUDGETS
from cascade_rev import setup, score_set, evaluate, DELAYS
from core import CFG

CLOCKS = ("C0", "C1", "C2", "C4")


def shares_rep(name, clock, d, seed):
    C, sc = setup(name, clock); H = 36 * 60 * sc; win = 60 * sc
    rng = np.random.default_rng([seed, d, 43 if name == "twitter" else 47, CLOCKS.index(clock)])
    tau = rng.choice(DELAYS, C.n) * sc if clock != "C4" else rng.random(C.n) * H / 2
    idx = np.arange(C.n); s, N = score_set(C, idx, idx, tau, win, seed + d, C.V)
    R = C.V - N; tie = rng.permutation(C.n); out = {}
    for sub, m in (("false", C.labels == CFG["primary_label"]), ("all", np.ones(C.n, bool))):
        J = evaluate({k: v[m] for k, v in s.items()}, R[m], tie[m], (0.1,))["0.1"]
        Vh = np.maximum(np.expm1(s["V"][m]), N[m])
        out[sub] = {"target_gap": J["target_gap"], "conversion": J["conversion"],
                    "true_share": float(R[m].sum() / max(C.V[m].sum(), 1)),
                    "observable_share": float(np.median(1 - N[m] / np.maximum(Vh, 1)))}
    return out


def allrefit_rep(name, b, seed):
    C, sc = setup(name, "C0"); win = 60 * sc
    rng = np.random.default_rng([seed, b, 53 if name == "twitter" else 59])
    idx = rng.integers(0, C.n, C.n) if b > 0 else np.arange(C.n)
    tau = rng.choice(DELAYS, C.n) * sc
    s, N = score_set(C, idx, idx, tau, win, seed + b, C.V)
    R = C.V[idx] - N; tie = rng.permutation(len(idx))
    return evaluate(s, R, tie, (0.05, 0.1, 0.2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["shares", "allrefit"])
    ap.add_argument("--n-draws", type=int, default=20); ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261112); ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(); T = Timer()
    if a.what == "shares":
        cells = {}
        for name in ("twitter", "weibo"):
            for ck in CLOCKS:
                reps = Parallel(n_jobs=a.jobs)(delayed(shares_rep)(name, ck, d, a.seed) for d in range(a.n_draws))
                for sub in ("false", "all"):
                    z = {k: float(np.mean([r[sub][k] for r in reps])) for k in reps[0][sub]}
                    z["conversion_fraction"] = z["conversion"] / z["target_gap"] if z["target_gap"] > 0 else None
                    cells[f"{name}-{ck}-{sub}"] = z
                print(name, ck, T(), flush=True)
        xs = [c for c in cells.values() if c["conversion_fraction"] is not None]
        rho = lambda k: float(np.corrcoef(np.argsort(np.argsort([c[k] for c in xs])), np.argsort(np.argsort([c["conversion_fraction"] for c in xs])))[0, 1])
        save("conversion_shares.json", {"seed": a.seed, "n_draws": a.n_draws, "budget": 0.1, "cells": cells,
                                        "spearman_true_share_vs_conversion_fraction": rho("true_share"),
                                        "spearman_observable_share_vs_conversion_fraction": rho("observable_share"), "seconds": T()})
    else:
        out = {"seed": a.seed, "n_boot": a.n_boot, "subset": "all cascades, matched clock (C0)", "sources": {}}
        for name in ("twitter", "weibo"):
            reps = Parallel(n_jobs=a.jobs)(delayed(allrefit_rep)(name, b, a.seed) for b in range(a.n_boot + 1))
            src = {}
            for q in reps[0]:
                src[q] = {}
                for k in reps[0][q]:
                    v = np.array([r[q][k] for r in reps]); src[q][k] = {"point": float(v[0]), "mean": float(v[1:].mean()), "ci95": pct(v[1:]), "share_pos": float((v[1:] > 0).mean())}
            out["sources"][name] = src; print(name, T(), flush=True)
        out["seconds"] = T(); save("cascade_refit_all.json", out)


if __name__ == "__main__":
    main()
