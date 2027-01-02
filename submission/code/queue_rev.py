"""Flagged-post queue revision analyses (Jan-Jun 2024 replay, constant r, no lag).

variants: base / drop_boundary (Task 2.4a) / no_author (no follower+verification inputs, Task 2.4c),
          each also scored under alternative value measures (Task 2.3).
refit   : training set resampled by calendar week and all models refit per replicate; each replicate's
          replay is paired with an independent calendar-week resample of the 2024 queue (Task 2.1).

Usage: python queue_rev.py {variants|refit} [--n-boot B] [--seed S] [--jobs J]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
import numpy as np
from joblib import Parallel, delayed
from common import ART, learner, pct, save, Timer
import x_queue as L
from x_experiment import Panel, NB
from core import PROC

CAPS = (0.02, 0.05, 0.1, 0.2)
POLS = ("R", "V", "conv", "R2", "velocity", "size", "greedy")
ALL_COLS = np.arange(11); NO_AUTHOR = np.arange(9); TWO = np.array([1, 3])
_S = None


def state():
    global _S
    if _S is None:
        P = Panel(); z = np.load(os.path.join(PROC, "x_panel.npz")); P.flag_h = z["flag_h"]
        cf = dict(np.load(ART / "results/rerun-20261011/x_noted_cf_rerun.npz"))
        created = z["created_s"].astype(np.int64)
        U = (P.group == "untreated") & np.isfinite(P.flag_h) & (P.flag_h < 36)
        rows, cum, kdisp, treated, _, _ = L.build_population(P, z, cf, L.SPLIT, created.max() + 1)
        tr = np.where(U & (created < L.SPLIT))[0]
        _S = dict(P=P, z=z, created=created, rows=rows, cum=cum, tr=tr, observed=kdisp >= 10 ** 6)
    return _S


def fit_models(S, tr, seed, cols, r2_poisson=False):
    X, N, V, R = L.training_rows(S["P"], tr, np.random.default_rng(L.CFG["seed"] + seed))
    # r2_poisson: two-input model fit with Poisson loss on raw remaining spread (ranking only, so no log needed)
    r2 = learner(seed, loss="poisson").fit(X[:, TWO], R) if r2_poisson else learner(seed).fit(X[:, TWO], np.log1p(R))
    return {"V": learner(seed).fit(X[:, cols], np.log1p(V)), "R": learner(seed).fit(X[:, cols], np.log1p(R)),
            "Vp": learner(seed, loss="poisson").fit(X[:, cols], V), "R2": r2}


def tables(S, M, cols):
    cum = S["cum"]; n = len(cum); z = S["z"]; r = S["rows"]
    logfol = np.log1p(z["followers"].astype(float)[r]); ver = z["verified"].astype(float)[r]
    nz = np.diff(cum, axis=1) > 0
    lastnz = np.concatenate([np.zeros((n, 1), np.int64), np.maximum.accumulate(np.where(nz, np.arange(1, NB + 1)[None, :], 0), axis=1)], 1)
    T = {k: np.zeros((n, NB + 1), np.float32) for k in ("R", "V", "conv", "R2", "velocity", "size")}
    for k in range(1, NB + 1):
        X = L.features(cum, lastnz, logfol, ver, k)
        T["R"][:, k] = M["R"].predict(X[:, cols]); T["V"][:, k] = M["V"].predict(X[:, cols])
        T["conv"][:, k] = M["Vp"].predict(X[:, cols]) - cum[:, k]; T["R2"][:, k] = M["R2"].predict(X[:, TWO])
        T["velocity"][:, k] = cum[:, k] - cum[:, max(k - 4, 0)]; T["size"][:, k] = cum[:, k]
    return T


def value_tables(cum):
    """Value of serving at credit bin kv under each measure: remaining, discounted (6 h, 12 h half-life), 6 h horizon."""
    inc = np.diff(cum, axis=1); n = len(cum)
    out = {"remaining": cum[:, [NB]] - cum}
    for name, hl in (("disc6", 24), ("disc12", 48)):
        w = 0.5 ** (1 / hl); D = np.zeros((n, NB + 1))
        for k in range(NB - 1, -1, -1):
            D[:, k] = w * (inc[:, k] + D[:, k + 1])
        out[name] = D
    idx = np.minimum(np.arange(NB + 1) + 24, NB)
    out["short6"] = cum[:, idx] - cum
    return out


def replay(S, T, val, cap):
    """Weekly served value for every policy; greedy uses the same value table as the credit (aligned)."""
    z = S["z"]; rows, cum = S["rows"], S["cum"]
    created = z["created_s"].astype(np.int64)[rows]
    arr_t = created + S["P"].flag_h[rows] * 3600.0; T0 = int(np.floor(arr_t.min() / L.EPOCH) * L.EPOCH)
    arr_epoch = np.floor((arr_t - T0) / L.EPOCH).astype(int)
    n_epochs = int(np.ceil((created.max() + 36 * 3600 - T0) / L.EPOCH)) + 1
    wk = L.week_of(n_epochs); rho = L.RHO_CONST
    vf = lambda i, kk: rho * val[i, np.minimum(kk, NB)]
    def greedy(i, kk, e):
        age = (T0 + (e + 1) * L.EPOCH - created[i]) / L.EPOCH
        return val[i, np.minimum(np.ceil(age).astype(int), NB)]
    out = {}
    for p in POLS:
        fn = greedy if p == "greedy" else (lambda tab: lambda i, kk, e: tab[i, kk])(T[p])
        per, _ = L.simulate(fn, vf, arr_epoch, created, n_epochs, T0, cap * len(rows), 0, L.CFG["seed"] + 7)
        out[p] = np.bincount(wk, weights=per, minlength=wk.max() + 1)
    return out


def variant_job(name, seed):
    S = state(); tr = S["tr"]; cols = ALL_COLS
    if name == "drop_boundary":
        tr = tr[S["created"][tr] + 36 * 3600 <= L.SPLIT]
    if name == "no_author":
        cols = NO_AUTHOR
    M = fit_models(S, tr, seed, cols, r2_poisson=name == "r2_poisson"); T = tables(S, M, cols); VT = value_tables(S["cum"])
    res = {"n_train_posts": int(len(tr))}
    for meas, val in VT.items():
        res[meas] = {}
        for cap in CAPS if meas == "remaining" else (0.1,):
            w = replay(S, T, val, cap)
            res[meas][str(cap)] = {p: float(w[p].sum() / w["greedy"].sum()) for p in POLS}
    return res


def observed_job(seed):
    """Replay posts needing no imputed suffix, including first display at or after 36 hours."""
    S = dict(state()); m = S["observed"]
    M = fit_models(S, S["tr"], seed, ALL_COLS)
    S["rows"], S["cum"] = S["rows"][m], S["cum"][m]
    T = tables(S, M, ALL_COLS); val = value_tables(S["cum"])["remaining"]
    res = {"n_posts": int(m.sum())}
    for cap in CAPS:
        w = replay(S, T, val, cap); res[str(cap)] = {p: float(w[p].sum() / w["greedy"].sum()) for p in POLS}
    return res


def decay_job(seed):
    """Note effect decaying with post age at service: credit of serving at bin kv is remaining spread x 0.5^(kv / half-life)."""
    S = state(); M = fit_models(S, S["tr"], seed, ALL_COLS); T = tables(S, M, ALL_COLS)
    rem = (S["cum"][:, [NB]] - S["cum"]).astype(float); res = {}
    for name, hl in (("effect_half_life_6h", 24), ("effect_half_life_12h", 48), ("effect_half_life_24h", 96)):
        val = rem * 0.5 ** (np.arange(NB + 1)[None, :] / hl); res[name] = {}
        for cap in CAPS:
            w = replay(S, T, val, cap); res[name][str(cap)] = {p: float(w[p].sum() / w["greedy"].sum()) for p in POLS}
    return res


def refit_job(b, seed):
    S = state(); rng = np.random.default_rng([seed, b, 41]); tr = S["tr"]
    if b > 0:  # calendar-week block bootstrap of the training posts
        wk = (S["created"][tr] - S["created"][tr].min()) // (7 * 86400)
        weeks = np.unique(wk); pick = rng.choice(weeks, len(weeks))
        by = {w: tr[wk == w] for w in weeks}; tr = np.concatenate([by[w] for w in pick])
    M = fit_models(S, tr, seed + b, ALL_COLS); T = tables(S, M, ALL_COLS); VT = value_tables(S["cum"])
    out = {}
    for cap in (0.02, 0.1):
        w = replay(S, T, VT["remaining"], cap); W = len(w["greedy"])
        wi = rng.integers(0, W, W) if b > 0 else np.arange(W)  # paired queue-week resample
        out[str(cap)] = {p: float(w[p][wi].sum() / w["greedy"][wi].sum()) for p in POLS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["variants", "refit", "observed", "r2loss", "decay"])
    ap.add_argument("--n-boot", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args(); Tm = Timer()
    if a.what == "observed":
        save("queue_observed.json", {"seed": a.seed, "rho": L.RHO_CONST, "lag_h": 0, **observed_job(a.seed), "seconds": Tm(),
                                     "note": "observed paths only (no imputed suffix, including first display at or after 36 h); seed-0 models; % of aligned greedy on this population"})
        return
    if a.what == "decay":
        save("queue_decay.json", {"seed": a.seed, "rho": L.RHO_CONST, "lag_h": 0, **decay_job(a.seed), "seconds": Tm(),
                                  "note": "note effect halves every 6/12/24 h of post age at service; greedy uses the same value"})
        return
    if a.what == "r2loss":
        save("queue_r2loss.json", {"seed": a.seed, "rho": L.RHO_CONST, "lag_h": 0, **variant_job("r2_poisson", a.seed), "seconds": Tm(),
                                   "note": "two-input remaining model fit with Poisson loss on raw counts; other rules as in base"})
        return
    if a.what == "variants":
        names = ("base", "drop_boundary", "no_author")
        res = Parallel(n_jobs=a.jobs)(delayed(variant_job)(nm, a.seed) for nm in names)
        save("queue_variants.json", {"seed": a.seed, "rho": L.RHO_CONST, "lag_h": 0, "variants": dict(zip(names, res)), "seconds": Tm(),
                                     "note": "values are shares of aligned greedy under the same value measure; base reproduces Table 2 seed 0"})
    else:
        reps = Parallel(n_jobs=a.jobs)(delayed(refit_job)(b, a.seed) for b in range(a.n_boot + 1))
        out = {"seed": a.seed, "n_boot": a.n_boot, "design": "training posts resampled by calendar week, all four models refit, replay paired with an independent 2024 queue-week resample", "caps": {}}
        for cap in reps[0]:
            c = {}
            for p in POLS:
                v = np.array([r[cap][p] for r in reps]); c[p] = {"point": float(v[0]), "ci95": pct(v[1:])}
            for nm, (x, y) in {"target_gap": ("R", "V"), "feature_gap": ("R", "R2"), "contrast": ("R2", "V"), "conversion": ("conv", "V"), "residual": ("R", "conv"), "R2_minus_velocity": ("R2", "velocity")}.items():
                v = np.array([r[cap][x] - r[cap][y] for r in reps]); c[nm] = {"point": float(v[0]), "ci95": pct(v[1:]), "share_pos": float((v[1:] > 0).mean())}
            out["caps"][cap] = c
        out["seconds"] = Tm(); save("queue_refit.json", out)


if __name__ == "__main__":
    main()
