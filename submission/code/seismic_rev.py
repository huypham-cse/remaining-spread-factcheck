"""Point-process baseline (SEISMIC-style expected remaining spread) and decision-age strata.

SEISMIC (Zhao et al., KDD 2015) estimates infectiousness p_t = N_t / sum_i Phi(t - t_i) from the reposts observed so far,
with the power-law memory kernel phi(s) = c0 for s <= s0 and c0 (s/s0)^-(1+theta) after (s0 = 5 min, theta = 0.242),
and expects p_t * sum_i [Phi(H - t_i) - Phi(t - t_i)] further first-generation reposts within the horizon.
shortcut: per-repost follower counts are not available (15-minute counts on X, event times only on Twitter/Weibo), so every
repost gets unit exposure and the branching (gamma) term is dropped; with a constant multiplier it would not change ranks.
It needs no training and no target choice. Kernel times are rescaled by the source's matched clock, like the horizon.

Usage: python seismic_rev.py [--draws D] [--jobs J]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse
import numpy as np
from joblib import Parallel, delayed
from common import oracle_value, save, Timer, BUDGETS
from cascade_rev import setup, score_set, DELAYS
from core import CFG

THETA, S0 = 0.242, 5.0  # minutes
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)  # value of one already-observed repost relative to a future one


def Phi(s, s0):
    """Integral of the normalised SEISMIC kernel from 0 to s (s in minutes, s0 = plateau length)."""
    s = np.maximum(np.asarray(s, float), 0.0)
    # phi = c0 on [0, s0], c0 (s/s0)^-(1+theta) after; total mass c0 (s0 + s0/theta) = 1
    c0 = 1.0 / (s0 + s0 / THETA)
    tail = c0 * s0 / THETA * (1 - (np.maximum(s, s0) / s0) ** (-THETA))
    return np.where(s <= s0, c0 * s, c0 * s0 + tail)


def seismic_scores(times_list, t, H, s0):
    """Expected remaining first-generation reposts within H for each item; times_list[i] = event ages (min) <= t."""
    out = np.zeros(len(times_list))
    for i, (ts, T) in enumerate(zip(times_list, t)):
        if len(ts) == 0:
            continue
        seen = Phi(T - ts, s0).sum()
        p = len(ts) / max(seen, 1e-9)
        out[i] = p * (Phi(H - ts, s0) - Phi(T - ts, s0)).sum()
    return out


def check_phi():
    s0 = 5.0
    assert abs(Phi(np.inf, s0) - 1) < 1e-12 and abs(Phi(s0, s0) - s0 / (s0 + s0 / THETA)) < 1e-12 and Phi(1e12, s0) < 1
    assert np.all(np.diff(Phi(np.linspace(0, 1e4, 1000), s0)) >= 0)


def cascade_rep(name, d, seed):
    C, sc = setup(name, "C0"); H = 36 * 60 * sc; s0 = S0 * sc
    rng = np.random.default_rng([seed, d, 61 if name == "twitter" else 67])
    tau = rng.choice(DELAYS, C.n) * sc; idx = np.arange(C.n)
    s, N = score_set(C, idx, idx, tau, 60 * sc, seed + d, C.V)
    # terminal target with two inputs (completes the 2x2 target x input design); same fold rule as score_set
    from cascade_rev import feats, TWO
    from common import learner
    X, _, _ = feats(C, idx, tau, 60 * sc)
    fold = np.random.default_rng(seed + d).permutation(5)[np.random.default_rng(seed + d + 1).integers(0, 5, C.n)][idx]
    s["V2"] = np.empty(C.n)
    for f in range(5):
        tr, te = fold != f, fold == f
        s["V2"][te] = learner(seed + d).fit(X[tr][:, TWO], np.log1p(C.V[tr])).predict(X[te][:, TWO])
    past = [C.times(i)[C.times(i) <= tau[i]] for i in idx]
    s["seismic"] = seismic_scores(past, tau, H, s0)
    s["seismic_final"] = N + seismic_scores(past, tau, np.inf, s0)  # SEISMIC's published target: final popularity
    s["seismic_final_H"] = N + s["seismic"]  # final size truncated at the value horizon H
    R = C.V - N; tie = rng.permutation(C.n); out = {}
    for sub, m in (("false", C.labels == CFG["primary_label"]), ("all", np.ones(C.n, bool))):
        out[sub] = {str(q): {r: oracle_value(v[m], R[m], q, tie[m]) for r, v in s.items()} for q in BUDGETS}
        out[sub]["alpha"] = {str(al): {r: oracle_value(s[r][m], R[m] + al * N[m], 0.1, tie[m]) for r in ("R", "V", "V2", "conv", "R2", "velocity", "seismic", "seismic_final", "seismic_final_H")} for al in ALPHAS}
    return out


def x_rep(d, seed):
    from x_rev import panel, draw_tau, crossfit
    from x_experiment import to_bin, NB
    P = panel(); n = len(P.U); rng = np.random.default_rng([seed, d, 71])
    k = to_bin(draw_tau(P, rng, np.arange(n))); X, N, vel, R = P.at(P.U, k)
    fold = np.random.default_rng([seed, d, 73]).integers(0, 5, n)
    s = {"R": crossfit(X, R, fold, seed + d), "V": crossfit(X, N + R, fold, seed + d), "R2": crossfit(X, R, fold, seed + d, [1, 3])}
    s["V2"] = crossfit(X, N + R, fold, seed + d, [1, 3])
    s["conv"] = np.expm1(s["V"]) - N; s["velocity"] = vel
    inc = np.diff(P.cum0[P.U], axis=1).astype(float); mid = (np.arange(NB) + 0.5) * 15.0  # bin midpoints (min)
    t = k * 15.0; sc = np.zeros(n); sc_inf = np.zeros(n)
    for i in range(n):  # counts per bin act as event multiplicities at bin midpoints
        w = inc[i, :k[i]]
        if w.sum() == 0:
            continue
        ts = mid[:k[i]]
        p = w.sum() / max((w * Phi(t[i] - ts, S0)).sum(), 1e-9)
        sc[i] = p * (w * (Phi(NB * 15.0 - ts, S0) - Phi(t[i] - ts, S0))).sum()
        sc_inf[i] = p * (w * (1 - Phi(t[i] - ts, S0))).sum()
    s["seismic"] = sc
    s["seismic_final"] = N + sc_inf
    s["seismic_final_H"] = N + sc
    tie = rng.permutation(n); out = {"all": {str(q): {r: oracle_value(v, R, q, tie) for r, v in s.items()} for q in BUDGETS}}
    out["all"]["alpha"] = {str(al): {r: oracle_value(s[r], R + al * N, 0.1, tie) for r in ("R", "V", "V2", "conv", "R2", "velocity", "seismic", "seismic_final", "seismic_final_H")} for al in ALPHAS}
    # decision-age strata (Q: does the target or feature gap change for early reviews?)
    age_h = k / 4.0; strata = {"<1h": age_h < 1, "1-6h": (age_h >= 1) & (age_h < 6), ">=6h": age_h >= 6}
    out["age_strata"] = {nm: {"n": int(m.sum()), **{r: oracle_value(s[r][m], R[m], 0.1, tie[m]) for r in ("R", "V", "R2", "conv", "seismic", "velocity")}} for nm, m in strata.items()}
    return out


def avg(objs):
    """Element-wise mean of identically shaped nested dicts of floats/ints."""
    if isinstance(objs[0], dict):
        return {k: avg([o[k] for o in objs]) for k in objs[0]}
    return float(np.mean(objs))


def mean_of(reps, path):
    def get(r):
        for p in path: r = r[p]
        return r
    return float(np.mean([get(r) for r in reps]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--draws", type=int, default=10); ap.add_argument("--x-draws", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261114); ap.add_argument("--jobs", type=int, default=6); a = ap.parse_args()
    check_phi(); T = Timer(); out = {"seed": a.seed, "kernel": {"s0_min": S0, "theta": THETA}, "sources": {}}
    for name in ("twitter", "weibo"):
        reps = Parallel(n_jobs=a.jobs)(delayed(cascade_rep)(name, d, a.seed) for d in range(a.draws))
        out["sources"][name] = avg(reps)
        print(name, T(), flush=True)
    reps = Parallel(n_jobs=min(a.jobs, 3))(delayed(x_rep)(d, a.seed) for d in range(a.x_draws))
    xa = avg(reps); out["sources"]["x"] = {"all": xa["all"]}; out["x_age_strata"] = xa["age_strata"]
    out["draws"] = {"cascades": a.draws, "x": a.x_draws}; out["seconds"] = T(); save("seismic.json", out)
    for s_, z in out["sources"].items():
        for sub, zz in z.items():
            print(s_, sub, {r: round(100 * v, 2) for r, v in zz["0.1"].items()})
            print("  alpha", {al: (round(100 * zz["alpha"][al]["R"], 1), round(100 * zz["alpha"][al]["V"], 1)) for al in zz["alpha"]})
    print(out["x_age_strata"])


if __name__ == "__main__":
    main()
