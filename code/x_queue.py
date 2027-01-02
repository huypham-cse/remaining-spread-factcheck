"""Queue replay on X posts flagged by Community Notes.

Population: every post created from 2024-01-01 to the end of the panel whose first note calling
it misleading was written within 36 hours (the flag), whether or not a note was later displayed.
Untreated posts keep their observed trajectories. For posts whose note was displayed inside the
panel, the trajectory after display is replaced by the no-note counterfactual from matched
untreated donors (x_effects.py), so every trajectory is a no-note trajectory.
Modelled: a checking capacity (a fixed share of arrivals spread evenly over time), a lag between
selection and display, and the note effect rho (a reduction of every later repost): constant
0.461 (Slaughter et al.), follower-dependent as reported by Chuai et al. (0.692 below and 0.558
above the median follower count), or a stress test from 0.60 to 0.10.

Every 15 minutes, in calendar order, each rule serves posts from the queue (flagged, not served,
inside the 36-hour window) by its score. Scores use only reposts up to the epoch end (last complete
bin); the value counts reposts from the first bin that starts after the epoch end plus the lag,
so no score sees the reposts it is credited with. Value of serving post i: rho_i * remaining reposts.

Models are trained on untreated posts created before 2024-01-01. Tuned parameters (HOaRC cap gamma,
Hawkes decay beta) are chosen on a validation queue of November-December 2023 posts with models
trained on earlier posts. Intervals: percentile bootstrap over calendar weeks; three model seeds.
"Community Notes as observed" serves the noted posts at their real display times.
"""
import json, os, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from core import CFG, PROC, RES
from x_experiment import Panel, NB

def _ts(s):
    return np.datetime64(s).astype("datetime64[s]").astype(np.int64)

SPLIT, VAL_START = _ts("2024-01-01T00:00:00"), _ts("2023-11-01T00:00:00")
EPOCH = 900
RHO_CONST = 0.461
RHO_FOL = (0.692, 0.558)  # Chuai et al. (arXiv:2409.08781) report these ATTs as proportional reductions
STALE_H = 6.0  # FIFO with a staleness cutoff serves only posts flagged within the last 6 hours
GAMMAS, BETAS = [20, 100, 500, 2500], [0.25, 0.5, 1.0, 2.0, 4.0]  # HOaRC cap, Hawkes decay per hour
SEEDS = [0, 1, 2]
POLICIES = ["random", "fifo", "fifo_stale", "newest_flag", "followers", "size_so_far", "pred_virality", "pred_virality_pois_minus_N",
            "velocity", "hawkes", "hoarc", "pred_remaining", "pred_remaining_x_rho", "greedy_oracle"]
STATIC = {"random", "fifo", "fifo_stale", "newest_flag", "followers", "size_so_far", "velocity", "hawkes", "greedy_oracle"}


def learner(seed, loss="squared_error"):
    return HistGradientBoostingRegressor(loss=loss, max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=50, random_state=seed)


def training_rows(P, rows, rng, per_post=4):
    """(post, age) pairs with ages uniform between the flag bin and the end of the panel."""
    kf = np.clip(np.ceil(P.flag_h[rows] * 4).astype(int), 1, NB - 1)
    rr = np.repeat(rows, per_post)
    lo = np.repeat(kf, per_post)
    k = lo + (rng.random(len(rr)) * (NB - lo)).astype(int)
    X, N, vel, R = P.at(rr, k)
    return X, N, N + R, R


def smear_factor(X, y_log, seed):
    """Duan smearing factor for exp back-transformation, from out-of-fold residuals (kept for reference)."""
    res = np.zeros(len(y_log))
    for tr, te in KFold(3, shuffle=True, random_state=seed).split(X):
        res[te] = y_log[te] - learner(seed).fit(X[tr], y_log[tr]).predict(X[te])
    return float(np.mean(np.exp(res)))


def features(cum, lastnz, logfol, verified, k):
    """The eleven features of x_experiment.Panel.at, for a cumulative matrix and a common bin k."""
    n = len(cum)
    g = lambda kk: cum[:, max(min(kk, NB), 0)].astype(float)
    N = g(k)
    since = (k - lastnz[:, k]).astype(float)
    return np.column_stack([np.log1p(N), np.full(n, np.log(max(k, 1) / 4.0)), np.log1p(N - g(k - 1)), np.log1p(N - g(k - 4)), np.log1p(N - g(k - 24)),
                            np.log1p(g(min(k, 1))), np.log1p(g(min(k, 4))), np.log1p(since), g(k // 2) / np.maximum(N, 1), logfol, verified])


def score_tables(cum, logfol, verified, models, gamma_models, betas):
    """Scores for every post at every bin 0..144 (column = last complete bin)."""
    n = len(cum)
    out = {k: np.zeros((n, NB + 1), np.float32) for k in ["pV", "pVp", "pR"] + [f"g{g}" for g in gamma_models]}
    nz = np.diff(cum, axis=1) > 0
    lastnz = np.concatenate([np.zeros((n, 1), np.int64), np.maximum.accumulate(np.where(nz, np.arange(1, NB + 1)[None, :], 0), axis=1)], 1)
    for k in range(1, NB + 1):
        X = features(cum, lastnz, logfol, verified, k)
        out["pV"][:, k] = models["V"].predict(X); out["pVp"][:, k] = models["Vp"].predict(X); out["pR"][:, k] = models["R"].predict(X)
        for g, m in gamma_models.items():
            out[f"g{g}"][:, k] = m.predict(X)
    vel = np.zeros((n, NB + 1), np.float32); last = np.zeros((n, NB + 1), np.float32)
    for k in range(1, NB + 1):
        vel[:, k] = cum[:, k] - cum[:, max(k - 4, 0)]; last[:, k] = cum[:, k] - cum[:, k - 1]
    inc = np.diff(cum, axis=1)  # reposts per bin, n x 144
    hawkes = {}
    for b in betas:
        h = np.zeros((n, NB + 1), np.float32); w = np.exp(-b / 4.0)
        for k in range(1, NB + 1):
            h[:, k] = h[:, k - 1] * w + inc[:, k - 1]
        hawkes[b] = h
    out.update(vel=vel, last=last, hawkes=hawkes)
    return out


def simulate(score, val_fn, arr_epoch, created, n_epochs, T0, cap_total, lag_bins, seed):
    rng = np.random.default_rng(seed)
    order = np.argsort(arr_epoch, kind="stable"); arr_sorted = arr_epoch[order]
    ptr, active = 0, np.zeros(0, int)
    credit, per_epoch = 0.0, cap_total / n_epochs
    out = np.zeros(n_epochs); age_sum, n_served = 0.0, 0
    for e in range(n_epochs):
        j = int(np.searchsorted(arr_sorted, e, side="right"))
        if j > ptr:
            active = np.concatenate([active, order[ptr:j]]); ptr = j
        age = (T0 + (e + 1) * EPOCH - created[active]) / EPOCH
        ks = np.floor(age).astype(int)            # last complete bin, seen by scores
        kv = np.ceil(age).astype(int) + lag_bins  # first bin credited to the note
        alive = kv < NB
        active, ks, kv = active[alive], ks[alive], kv[alive]
        credit += per_epoch
        c = min(int(credit), len(active)); credit -= int(credit)
        if c == 0 or len(active) == 0:
            continue
        s = score(active, np.minimum(ks, NB), e)
        s = s + rng.random(len(s)) * 1e-9 * (np.abs(s).max() + 1)
        pick = np.argpartition(-s, c - 1)[:c]
        out[e] = val_fn(active[pick], kv[pick]).sum(); age_sum += ks[pick].sum() / 4.0; n_served += c
        keep = np.ones(len(active), bool); keep[pick] = False
        active = active[keep]
    return out, age_sum / max(n_served, 1)


def build_population(P, z, cf, start, end):
    created = z["created_s"].astype(np.int64)
    flag_ok = np.isfinite(P.flag_h) & (P.flag_h < 36)
    inwin = (created >= start) & (created < end)
    rows = np.where(flag_ok & inwin & ((P.group == "untreated") | (P.group == "treated")))[0]
    cum = P.cum0[rows].astype(np.float64)
    # replace post-display trajectories of noted posts by their no-note counterfactuals
    pos = {r: i for i, r in enumerate(rows)}
    n_rep = 0
    kdisp = np.full(len(rows), 10 ** 6)
    for r, kd, path in zip(cf["rows"], cf["k_display"], cf["cf_cum"]):
        if r in pos:
            cum[pos[r]] = path; kdisp[pos[r]] = kd; n_rep += 1
    treated = P.group[rows] == "treated"
    # noted posts displayed after the panel keep their (untreated) observed trajectory
    dl = P.delay_h[rows]
    kdisp[treated & (dl * 4 >= NB)] = 10 ** 6
    drop = treated & ~np.isin(rows, cf["rows"]) & (dl * 4 < NB)  # displayed in the first 15 minutes: no counterfactual
    keep = ~drop
    return rows[keep], cum[keep], kdisp[keep], treated[keep], int(n_rep), int(drop.sum())


def run_queue(P, z, rows, cum, models, gamma_models, betas, rho_variants, configs, seed, extra_scores=None):
    created = z["created_s"].astype(np.int64)[rows]
    fol = z["followers"].astype(float)[rows]; logfol = np.log1p(fol); ver = z["verified"].astype(float)[rows]
    n = len(rows)
    V = cum[:, NB]
    tabs = score_tables(cum, logfol, ver, models, gamma_models, betas)
    arr_t = created + P.flag_h[rows] * 3600.0
    T0 = int(np.floor(arr_t.min() / EPOCH) * EPOCH)
    arr_epoch = np.floor((arr_t - T0) / EPOCH).astype(int)
    n_epochs = int(np.ceil((created.max() + 36 * 3600 - T0) / EPOCH)) + 1
    stat_rand = np.random.default_rng(seed).random(n)
    results = {}
    for (vname, cap, lag_h) in configs:
        rho = rho_variants[vname](fol)
        lag = int(round(lag_h * 4))
        val_fn = lambda idx, kk: rho[idx] * (V[idx] - cum[idx, np.minimum(kk, NB)])
        def stale(idx, kk, e):
            age_flag = (T0 + (e + 1) * EPOCH - arr_t[idx]) / 3600.0
            return np.where(age_flag <= STALE_H, -arr_t[idx], -1e18)
        scores = {
            "random": lambda idx, kk, e: stat_rand[idx], "fifo": lambda idx, kk, e: -arr_t[idx], "fifo_stale": stale,
            "newest_flag": lambda idx, kk, e: arr_t[idx], "followers": lambda idx, kk, e: fol[idx],
            "size_so_far": lambda idx, kk, e: cum[idx, kk], "pred_virality": lambda idx, kk, e: tabs["pV"][idx, kk],
            "pred_virality_pois_minus_N": lambda idx, kk, e: tabs["pVp"][idx, kk] - cum[idx, kk],
            "velocity": lambda idx, kk, e: tabs["vel"][idx, kk],
            "hawkes": lambda idx, kk, e: tabs["hawkes"][betas[0]][idx, kk],
            "hoarc": lambda idx, kk, e: tabs["last"][idx, kk] + np.expm1(tabs[f"g{list(gamma_models)[0]}"][idx, kk]),
            "pred_remaining": lambda idx, kk, e: tabs["pR"][idx, kk],
            "pred_remaining_x_rho": lambda idx, kk, e: np.expm1(tabs["pR"][idx, kk]) * rho[idx],
            "greedy_oracle": lambda idx, kk, e: rho[idx] * (V[idx] - cum[idx, np.minimum(np.minimum(kk, NB) + 1 + lag, NB)]),
        }
        if extra_scores:
            scores.update(extra_scores(tabs, cum, rho))
        res = {}
        for pol, fn in scores.items():
            if seed != SEEDS[0] and pol in STATIC:
                continue
            per, age = simulate(fn, val_fn, arr_epoch, created, n_epochs, T0, cap * n, lag, CFG["seed"] + 7)
            res[pol] = (per, age)
        results[(vname, cap, lag_h)] = res
    return results, n_epochs, T0


def week_of(n_epochs):
    return (np.arange(n_epochs) * EPOCH) // (7 * 86400)


def main():
    t0 = time.time()
    P = Panel()
    z = np.load(os.path.join(PROC, "x_panel.npz"))
    P.flag_h = z["flag_h"]
    created_all = z["created_s"].astype(np.int64)
    cf = dict(np.load(os.path.join(PROC, "x_noted_cf.npz")))
    U = (P.group == "untreated") & np.isfinite(P.flag_h) & (P.flag_h < 36)
    T = P.group == "treated"
    med_gap = float(np.nanmedian((P.delay_h - P.flag_h)[T & (created_all >= SPLIT)]))
    lag_cal = float(round(med_gap))
    med_fol = float(np.median(z["followers"][U]))
    rho_variants = {"const": lambda f: np.full(len(f), RHO_CONST),
                    "followers_published": lambda f: np.where(f <= med_fol, RHO_FOL[0], RHO_FOL[1]),
                    "followers_stress": lambda f: 0.60 - 0.50 * (np.argsort(np.argsort(f)) + 0.5) / len(f)}

    # ---------- validation: tune HOaRC gamma and Hawkes beta on Nov-Dec 2023 ----------
    rng = np.random.default_rng(CFG["seed"])
    tr_v = np.where(U & (created_all < VAL_START))[0]
    Xtr, Ntr, Vtr, Rtr = training_rows(P, tr_v, rng)
    mods_v = {"V": learner(0).fit(Xtr, np.log1p(Vtr)), "R": learner(0).fit(Xtr, np.log1p(Rtr)), "Vp": learner(0, "poisson").fit(Xtr, Vtr)}
    gm_v = {g: learner(0).fit(Xtr, np.log1p(np.minimum(Rtr, g))) for g in GAMMAS}
    rows_v, cum_v, _, _, _, _ = build_population(P, z, cf, VAL_START, SPLIT)
    rows_v, cum_v = rows_v[P.group[rows_v] == "untreated"], cum_v[P.group[rows_v] == "untreated"]
    def tune_scores(tabs, cum, rho):
        d = {f"hoarc_{g}": (lambda g: lambda idx, kk, e: tabs["last"][idx, kk] + np.expm1(tabs[f"g{g}"][idx, kk]))(g) for g in GAMMAS}
        d.update({f"hawkes_{b}": (lambda b: lambda idx, kk, e: tabs["hawkes"][b][idx, kk])(b) for b in BETAS})
        return d
    vres, _, _ = run_queue(P, z, rows_v, cum_v, mods_v, gm_v, BETAS, rho_variants, [("const", 0.1, 0.0)], SEEDS[0], tune_scores)
    vv = vres[("const", 0.1, 0.0)]
    gamma = max(GAMMAS, key=lambda g: vv[f"hoarc_{g}"][0].sum()); beta = max(BETAS, key=lambda b: vv[f"hawkes_{b}"][0].sum())
    tuning = {"gamma_values": {str(g): float(vv[f"hoarc_{g}"][0].sum() / vv["greedy_oracle"][0].sum()) for g in GAMMAS},
              "beta_values": {str(b): float(vv[f"hawkes_{b}"][0].sum() / vv["greedy_oracle"][0].sum()) for b in BETAS},
              "gamma": gamma, "beta": beta, "n_validation_posts": int(len(rows_v))}
    print("tuning", tuning, round(time.time() - t0), flush=True)

    # ---------- main queue: Jan-Jun 2024 ----------
    rows, cum, kdisp, treated, n_rep, n_drop = build_population(P, z, cf, SPLIT, created_all.max() + 1)
    n = len(rows)
    share_noted = float(treated.mean())
    cap_cal = round(share_noted, 2)
    configs = [("const", c, 0.0) for c in [0.02, 0.05, 0.1, cap_cal, 0.2, 0.5]]
    configs += [("const", 0.1, l) for l in [2.0, 6.0, lag_cal]] + [("const", cap_cal, lag_cal)]
    configs += [(v, c, 0.0) for v in ["followers_published", "followers_stress"] for c in [0.02, 0.05, 0.1, 0.2, 0.5]]
    configs = list(dict.fromkeys(configs))
    tr = np.where(U & (created_all < SPLIT))[0]
    raw = {"info": {}, "runs": []}
    created = created_all[rows]
    fol = z["followers"].astype(float)[rows]
    V = cum[:, NB]
    flag_bin = np.ceil(P.flag_h[rows] * 4).astype(int)
    R_flag = V - cum[np.arange(n), np.minimum(flag_bin, NB)]
    arr_t = created + P.flag_h[rows] * 3600.0
    # Community Notes as observed: noted posts served at their real display time (value from the next bin)
    real_val_bins = np.where(kdisp < NB, kdisp + 1, NB)
    raw["info"] = {"n_train_posts": int(len(tr)), "n_queue_posts": int(n), "n_noted_in_queue": int(treated.sum()),
                   "n_noted_counterfactual": n_rep, "n_noted_dropped": n_drop, "share_noted": share_noted, "cap_calibrated": cap_cal,
                   "median_flag_to_display_h": med_gap, "lag_calibrated_h": lag_cal, "median_followers": med_fol,
                   "rho_followers": RHO_FOL, "rho_const": RHO_CONST, "flag_hours_median": float(np.median(P.flag_h[rows])),
                   "share_spread_after_flag": float(R_flag.sum() / V.sum()), "tuning": tuning,
                   "share_noted_displayed_in_panel": float((kdisp[treated] < NB).mean())}
    print(raw["info"], round(time.time() - t0), flush=True)
    for seed in SEEDS:
        rs = np.random.default_rng(CFG["seed"] + seed)
        Xtr, Ntr, Vtr, Rtr = training_rows(P, tr, rs)
        mods = {"V": learner(seed).fit(Xtr, np.log1p(Vtr)), "R": learner(seed).fit(Xtr, np.log1p(Rtr)), "Vp": learner(seed, "poisson").fit(Xtr, Vtr)}
        gm = {gamma: learner(seed).fit(Xtr, np.log1p(np.minimum(Rtr, gamma)))}
        print("seed", seed, "models", round(time.time() - t0), flush=True)
        res, n_epochs, T0 = run_queue(P, z, rows, cum, mods, gm, [beta], rho_variants, configs, seed)
        wk = week_of(n_epochs)
        real_epoch = np.floor((created + np.minimum(kdisp, NB) * EPOCH - T0) / EPOCH).astype(int)
        for key, r in res.items():
            rho = rho_variants[key[0]](fol)
            weekly = {p: np.bincount(wk, weights=v[0], minlength=wk.max() + 1).tolist() for p, v in r.items()}
            ages = {p: float(v[1]) for p, v in r.items()}
            if seed == SEEDS[0]:
                rv = np.where(treated & (kdisp < NB), rho * (V - cum[np.arange(n), np.minimum(real_val_bins, NB)]), 0.0)
                ok = treated & (kdisp < NB) & (real_epoch >= 0) & (real_epoch < n_epochs)
                weekly["community_notes_observed"] = np.bincount(wk[real_epoch[ok]], weights=rv[ok], minlength=wk.max() + 1).tolist()
            raw["runs"].append({"seed": seed, "variant": key[0], "capacity": key[1], "lag_h": key[2], "weekly": weekly, "mean_age_served_h": ages,
                                "total_after_flag": float(R_flag.sum())})
        print("seed", seed, "done", round(time.time() - t0), flush=True)
        json.dump(raw, open(os.path.join(RES, "x_queue_raw.json"), "w"))
    # untreated-only population (the round-3 design), constant effect, capacity 10%, lag 0, seed 0
    keepU = ~treated
    rs = np.random.default_rng(CFG["seed"])
    Xtr, Ntr, Vtr, Rtr = training_rows(P, tr, rs)
    mods = {"V": learner(0).fit(Xtr, np.log1p(Vtr)), "R": learner(0).fit(Xtr, np.log1p(Rtr)), "Vp": learner(0, "poisson").fit(Xtr, Vtr)}
    gm = {gamma: learner(0).fit(Xtr, np.log1p(np.minimum(Rtr, gamma)))}
    resU, n_epU, _ = run_queue(P, z, rows[keepU], cum[keepU], mods, gm, [beta], rho_variants, [("const", 0.1, 0.0)], SEEDS[0])
    raw["untreated_only"] = {p: float(v[0].sum() / resU[("const", 0.1, 0.0)]["greedy_oracle"][0].sum()) for p, v in resU[("const", 0.1, 0.0)].items()}
    json.dump(raw, open(os.path.join(RES, "x_queue_raw.json"), "w"))
    summarise(raw)
    print("done", round(time.time() - t0), flush=True)


def summarise(raw):
    rng = np.random.default_rng(CFG["seed"])
    out = {"info": raw["info"], "untreated_only": raw.get("untreated_only"), "cells": []}
    keys = sorted({(r["variant"], r["capacity"], r["lag_h"]) for r in raw["runs"]})
    for key in keys:
        runs = [r for r in raw["runs"] if (r["variant"], r["capacity"], r["lag_h"]) == key]
        pols = {}
        for p in runs[0]["weekly"]:
            pols[p] = np.mean([np.array(r["weekly"][p]) for r in runs if p in r["weekly"]], axis=0)
        W = len(pols["greedy_oracle"])
        boots = rng.integers(0, W, (1000, W))
        orc = pols["greedy_oracle"]
        tot = runs[0]["total_after_flag"]
        cell = {"variant": key[0], "capacity": key[1], "lag_h": key[2], "n_seeds": len(runs), "rules": {}, "paired": {},
                "mean_age_served_h": runs[0]["mean_age_served_h"]}
        for p, w in pols.items():
            bs = w[boots].sum(1) / orc[boots].sum(1); sa = w[boots].sum(1) / tot
            cell["rules"][p] = {"vs_oracle": float(w.sum() / orc.sum()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                                "averted": float(w.sum() / tot), "averted_lo": float(np.percentile(sa, 2.5)), "averted_hi": float(np.percentile(sa, 97.5)),
                                "seed_values": [float(np.sum(r["weekly"][p]) / orc.sum()) for r in runs if p in r["weekly"]]}
        for a, b in [("pred_remaining", "pred_virality"), ("pred_remaining", "pred_virality_pois_minus_N"), ("pred_remaining", "size_so_far"),
                     ("pred_remaining", "velocity"), ("pred_remaining", "hoarc"), ("pred_remaining", "hawkes"), ("velocity", "pred_virality"),
                     ("pred_virality_pois_minus_N", "pred_virality"), ("hoarc", "pred_remaining"), ("pred_remaining_x_rho", "pred_remaining"),
                     ("pred_remaining", "community_notes_observed"), ("velocity", "community_notes_observed"), ("size_so_far", "community_notes_observed")]:
            if a in pols and b in pols:
                d = (pols[a][boots].sum(1) - pols[b][boots].sum(1)) / orc[boots].sum(1)
                r_ = pols[a][boots].sum(1) / np.maximum(pols[b][boots].sum(1), 1e-9)
                cell["paired"][f"{a}-{b}"] = {"mean": float((pols[a].sum() - pols[b].sum()) / orc.sum()), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}
                cell["paired"][f"{a}/{b}"] = {"mean": float(pols[a].sum() / max(pols[b].sum(), 1e-9)), "lo": float(np.percentile(r_, 2.5)), "hi": float(np.percentile(r_, 97.5))}
        out["cells"].append(cell)
    json.dump(out, open(os.path.join(RES, "x_queue.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
