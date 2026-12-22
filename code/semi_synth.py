"""Semi-synthetic prioritisation experiment on real cascades.

Observed: every cascade's event times (so N_i(tau), V_i and the remaining spread R_i(tau)
are observed for any age tau). Modelled: the age tau_i at which the intervention arrives
(drawn from the empirical Community Notes delay distribution, optionally rescaled or
coupled to cascade size) and the intervention effect (Delta_i = rho * R_i, thinning model).
All ranking metrics are invariant to a constant rho, so rho does not enter this script.

Usage: python semi_synth.py {twitter|weibo} {main|scales|fixed|copula}
"""
import json, os, sys, time
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
OUT = os.environ.get("COUNTERACT_DEBUG_DIR", "")  # debugging only: alternative in/out directory
from core import Cascades, CFG, RES, all_metrics, discordance
OUT = OUT or RES

RULES = ["random", "size_so_far", "oracle_virality", "pred_virality", "velocity", "pred_remaining", "oracle_remaining"]


def crossfit(X, y, seed, folds):
    out = np.zeros(len(y))
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=50, random_state=seed)
        m.fit(X[tr], np.log1p(y[tr]))
        out[te] = m.predict(X[te])
    return out


def scores_for(C, tau, seed, vel_win):
    X, names, N, vel = C.features(tau, vel_win)
    R = C.V - N
    rng = np.random.default_rng(seed)
    sc = {"random": rng.random(C.n), "size_so_far": N, "oracle_virality": C.V, "velocity": vel,
          "oracle_remaining": R}
    sc["pred_virality"] = crossfit(X, C.V, seed, CFG["n_folds"])
    sc["pred_remaining"] = crossfit(X, R, seed, CFG["n_folds"])
    sc["pred_virality_minus_N"] = np.maximum(np.expm1(sc["pred_virality"]) - N, 0.0)
    return sc, R, N


def evaluate(sc, R, V, idx, rng):
    """Metrics on the cascades in idx (a bootstrap sample or the full evaluation subset)."""
    g = R[idx]; out = {}; best = None
    for r, s in sc.items():
        out[r], best = all_metrics(s[idx], g, CFG["budgets"], rng, best)
    return out


def draw_delays(pool, n, rng, scale=1.0, V=None, corr=0.0):
    """iid draws from the empirical delay pool (minutes); with corr != 0 the delays are
    coupled to cascade size through a Gaussian copula with that correlation."""
    if V is None or corr == 0.0:
        return rng.choice(pool, n) * scale
    zV = norm.ppf((rankdata(V + rng.random(n) * 1e-6) - 0.5) / n)
    z = corr * zV + np.sqrt(1 - corr ** 2) * rng.standard_normal(n)
    return np.quantile(pool, norm.cdf(z)) * scale


PAIRS = [("pred_remaining", "pred_virality_minus_N"), ("pred_virality_minus_N", "pred_virality"), ("pred_remaining", "pred_virality"), ("pred_remaining", "oracle_virality"), ("pred_remaining", "size_so_far"),
         ("velocity", "oracle_virality"), ("velocity", "size_so_far"), ("pred_remaining", "velocity"), ("oracle_virality", "size_so_far")]


def describe(V, N, R):
    lv, lr = np.log1p(V), np.log1p(R)
    r = float(np.corrcoef(lv, lr)[0, 1]); s = float(lr.std())
    dv, dn = discordance(V, R), discordance(N, R)
    d = {"inversion_rate_V_vs_R": dv[0], "inversion_rate_N_vs_R": dn[0], "inversion_all_pairs_V_vs_R": dv[1], "inversion_all_pairs_N_vs_R": dn[1],
         "share_spread_remaining": float(R.sum() / V.sum()), "share_cascades_dead": float((R == 0).mean()),
         "top10pct_share_of_remaining": float(np.sort(R)[::-1][:max(1, len(R) // 10)].sum() / max(R.sum(), 1)),
         "corr_log1pV_log1pR": r, "sd_log1pR": s, "thm3_inversion_pred": float(0.5 - np.arcsin(r) / np.pi)}
    for q in CFG["budgets"]:
        zq = norm.ppf(1 - q)
        d[f"thm3_capture_pred@{q}"] = float(norm.cdf(abs(r) * s - zq) / norm.cdf(s - zq))
    return d


def run_config(C, subsets, pool, mode, val, n_draws, n_boot, seed, vel_win, extra=None, horizon_min=None):
    """One delay configuration; scores are computed once per draw and evaluated on every subset.
    Cascades are cut at horizon_min, the analogue of the 36-hour X panel."""
    rng = np.random.default_rng(seed)
    if horizon_min is not None:
        C = C.truncated(horizon_min)
    acc = {k: ([], [], []) for k in subsets}
    for d in range(n_draws):
        if mode == "fixed":
            tau = np.full(C.n, val * 60.0)
        elif mode == "scale":
            tau = draw_delays(pool, C.n, rng, scale=val)
        elif mode == "copula":
            tau = draw_delays(pool, C.n, rng, V=C.V, corr=val)
        sc, R, N = scores_for(C, tau, seed + 1000 * d, vel_win)
        for k, ev in subsets.items():
            acc[k][0].append(evaluate(sc, R, C.V, ev, rng))
            acc[k][2].append(describe(C.V[ev], N[ev], R[ev]))
            for b in range(n_boot):
                acc[k][1].append(evaluate(sc, R, C.V, rng.choice(ev, len(ev)), rng))
    out = []
    for k, ev in subsets.items():
        point, boot, desc = acc[k]
        res = {"mode": mode, "value": val, "subset": k, "horizon_min": horizon_min, "n_eval": int(len(ev)), "n_draws": n_draws, "n_boot": n_boot, "velocity_window_min": vel_win, "rules": {}, "desc": {}, "paired": {}}
        res.update(extra or {})
        for r in point[0]:
            res["rules"][r] = {}
            for m in point[0][r]:
                pts = np.array([p[r][m] for p in point]); bs = np.array([p[r][m] for p in boot])
                res["rules"][r][m] = {"mean": float(np.nanmean(pts)), "lo": float(np.nanpercentile(bs, 2.5)), "hi": float(np.nanpercentile(bs, 97.5))}
        for x in desc[0]:
            v = np.array([y[x] for y in desc]); res["desc"][x] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
        for a, b_ in PAIRS:
            for m in ["capture@0.1", "autoc_ratio"]:
                dp = np.array([p[a][m] - p[b_][m] for p in point]); db = np.array([p[a][m] - p[b_][m] for p in boot])
                res["paired"][f"{a}-{b_}:{m}"] = {"mean": float(np.nanmean(dp)), "lo": float(np.nanpercentile(db, 2.5)), "hi": float(np.nanpercentile(db, 97.5))}
        out.append(res)
    return out


def main():
    name, what = sys.argv[1], sys.argv[2]
    C = Cascades(name)
    pool = np.load(os.path.join(OUT, "cn_delays.npz"))["delay_min"] if what != "fixed" else None
    if pool is not None:
        pool = pool[pool < 36 * 60]  # as on X: notes that arrive inside the 36-hour window
    desc = json.load(open(os.path.join(RES, "descriptives.json")))[name]["false"]
    seed = CFG["seed"]
    subsets = {"false": np.where(C.labels == CFG["primary_label"])[0], "all": np.arange(C.n)}
    out, t0 = [], time.time()
    if what == "main":
        for clock, sc in [("matched", desc["matched_scale"]), ("raw", 1.0)]:
            # the velocity window follows the clock: one X hour becomes sc hours on this platform
            out += run_config(C, subsets, pool, "scale", sc, CFG["n_delay_draws"], CFG["n_bootstrap"], seed, CFG["velocity_window_min"] * sc, {"clock": clock},
                              horizon_min=36 * 60 * sc)
            print(clock, time.time() - t0, flush=True)
    else:
        grid = {"scales": ("scale", CFG["delay_scales"]), "fixed": ("fixed", CFG["fixed_delays_hours"]),
                "copula": ("copula", CFG["copula_correlations"])}[what]
        prim = {"false": subsets["false"]}
        for v in grid[1]:
            pool_v = pool * desc["matched_scale"] if what == "copula" else pool  # copula sweep runs on the matched clock
            out += run_config(C, prim, pool_v, grid[0], v, 1 if grid[0] == "fixed" else 10, 100, seed, CFG["velocity_window_min"] * desc["matched_scale"],
                              horizon_min=36 * 60 * desc["matched_scale"])
            print(what, v, time.time() - t0, flush=True)
    json.dump(out, open(os.path.join(OUT, f"semi_{name}_{what}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
