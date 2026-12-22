"""Prioritisation experiment on X posts that received Community Notes (15-minute repost panel).

Part A (semi-synthetic, untreated posts): the repost trajectory is observed and unaffected by
any note. The age tau_i at which a note would arrive is MODELLED: it is drawn from the real
delays of treated posts in the same ventile of first-hour reposts ("matched"), or i.i.d. from
all real delays ("iid"), or set to a common value ("fixed"). The uplift is MODELLED as
proportional to the observed remaining spread R_i = V_i - N_i(tau_i) within the 36-hour window.
Part B (observed, treated posts): real delays; the gain is the observed post-note repost count,
which is proportional to the uplift under a constant proportional effect. Predictors are
trained on untreated posts only and applied to treated posts.

Usage: python x_experiment.py {main|iid|fixed|scaled|matched_all|h24}
  matched_all: late notes (after the horizon) are kept, with zero remaining spread
  h24: the panel is cut at 24 hours instead of 36
"""
import json, os, sys, time
import numpy as np
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from core import CFG, PROC, RES, all_metrics, discordance

NB = 144
BUDGETS = CFG["budgets"]
GRID = sorted(set(BUDGETS + [0.01, 0.02, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]))  # targeting-curve grid
# reduction in repost growth after attachment by post age at attachment (Slaughter et al., Fig. 4A)
RHO_STEPS = [(12.0, 0.496), (23.0, 0.441), (47.0, 0.388)]


def rho_of_delay(tau_h):
    out = np.full(len(tau_h), RHO_STEPS[-1][1])
    for edge, rho in reversed(RHO_STEPS):
        out[np.asarray(tau_h) < edge] = rho
    return out
PAIRS = [("pred_remaining", "pred_virality_minus_N"), ("pred_virality_minus_N", "pred_virality"), ("pred_remaining_x_rho", "pred_virality"), ("pred_remaining_x_rho", "pred_remaining"), ("pred_remaining", "followers"), ("pred_remaining", "pred_virality"), ("pred_remaining", "size_so_far"), ("pred_remaining", "oracle_virality"),
         ("pred_remaining", "velocity"), ("velocity", "size_so_far"), ("velocity", "pred_virality"), ("oracle_virality", "size_so_far")]


class Panel:
    def __init__(self):
        z = np.load(os.path.join(PROC, "x_panel.npz"))
        self.group, self.delay_h = z["group"], z["delay_h"]
        self.cum0 = np.concatenate([np.zeros((len(self.group), 1), np.int64), np.cumsum(z["counts"], 1, dtype=np.int64)], 1)
        nz = z["counts"] > 0
        idx = np.where(nz, np.arange(1, NB + 1)[None, :], 0)
        self.lastnz0 = np.concatenate([np.zeros((len(self.group), 1), np.int64), np.maximum.accumulate(idx, 1)], 1)
        self.logfol = np.log1p(z["followers"].astype(float)); self.verified = z["verified"].astype(float)
        self.V = self.cum0[:, NB].astype(float)

    def at(self, rows, k, H=NB):
        """Features, size so far, velocity (last hour) and remaining spread at decision bin k,
        with the cascade observed up to bin H (36 h by default)."""
        c = self.cum0[rows]
        k = np.minimum(k, H)
        ar = np.arange(len(rows))
        g = lambda kk: c[ar, np.clip(kk, 0, NB)].astype(float)
        N = g(k)
        last1, last4, last24 = N - g(k - 1), N - g(k - 4), N - g(k - 24)
        first1, first4 = g(np.minimum(k, 1)), g(np.minimum(k, 4))
        since = (k - self.lastnz0[rows][ar, k]).astype(float)
        X = np.column_stack([np.log1p(N), np.log(k / 4.0), np.log1p(last1), np.log1p(last4), np.log1p(last24),
                             np.log1p(first1), np.log1p(first4), np.log1p(since), g(k // 2) / np.maximum(N, 1),
                             self.logfol[rows], self.verified[rows]])
        return X, N, last4, c[ar, H].astype(float) - N


def to_bin(tau_h, H=NB):
    """Decision bin: end of the 15-minute bin in which the note arrives; a note at or after the
    horizon gets bin H, where the remaining spread within the horizon is zero."""
    return np.clip(np.ceil(np.asarray(tau_h) * 4).astype(int), 1, H)


def fit(X, y, seed):
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=50, random_state=seed)
    return m.fit(X, np.log1p(y))


def crossfit(X, y, seed):
    out = np.zeros(len(y))
    for tr, te in KFold(CFG["n_folds"], shuffle=True, random_state=seed).split(X):
        out[te] = fit(X[tr], y[tr], seed).predict(X[te])
    return out


def metrics(sc, gain, idx, rng):
    g = gain[idx]; out = {}; best = None
    for r, s in sc.items():
        out[r], best = all_metrics(s[idx], g, GRID, rng, best)
    return out


def describe(V, N, R, rng):
    sub = rng.choice(len(V), min(3000, len(V)), replace=False)
    lv, lr = np.log1p(V), np.log1p(R)
    r = float(np.corrcoef(lv, lr)[0, 1]); s = float(lr.std())
    dv, dn = discordance(V[sub], R[sub]), discordance(N[sub], R[sub])
    d = {"inversion_rate_V_vs_R": dv[0], "inversion_rate_N_vs_R": dn[0], "inversion_all_pairs_V_vs_R": dv[1], "inversion_all_pairs_N_vs_R": dn[1],
         "share_spread_remaining": float(R.sum() / V.sum()), "remaining_total": float(R.sum()), "spread_total": float(V.sum()),
         "oracle_top10pct_remaining": float(np.sort(R)[::-1][:int(round(0.1 * len(R)))].sum()), "share_cascades_dead": float((R == 0).mean()),
         "top10pct_share_of_remaining": float(np.sort(R)[::-1][:len(R) // 10].sum() / R.sum()),
         "corr_log1pV_log1pR": r, "sd_log1pR": s, "thm3_inversion_pred": float(0.5 - np.arcsin(r) / np.pi)}
    for q in BUDGETS:
        zq = norm.ppf(1 - q)
        d[f"thm3_capture_pred@{q}"] = float(norm.cdf(abs(r) * s - zq) / norm.cdf(s - zq))
    return d


def summarise(points, boots, descs, extra):
    res = dict(extra); res["rules"] = {}; res["paired"] = {}; res["desc"] = {}
    for r in points[0]:
        res["rules"][r] = {}
        for m in points[0][r]:
            p = np.array([x[r][m] for x in points]); b = np.array([x[r][m] for x in boots])
            res["rules"][r][m] = {"mean": float(p.mean()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}
    for a, b_ in PAIRS:
        if a in points[0] and b_ in points[0]:
            for m in ["capture@0.1", "autoc_ratio"]:
                p = np.array([x[a][m] - x[b_][m] for x in points]); b = np.array([x[a][m] - x[b_][m] for x in boots])
                res["paired"][f"{a}-{b_}:{m}"] = {"mean": float(p.mean()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}
    for k in descs[0]:
        v = np.array([x[k] for x in descs]); res["desc"][k] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
    return res


def main():
    what = sys.argv[1]
    P = Panel()
    rng = np.random.default_rng(CFG["seed"])
    H = 96 if what == "h24" else NB  # observation horizon in bins (24 h or 36 h)
    U = np.where(P.group == "untreated")[0]
    T = np.where((P.group == "treated") & (P.delay_h < H / 4))[0]
    Tk = to_bin(P.delay_h[T], H)
    T_all = np.where(P.group == "treated")[0]  # including notes after the horizon
    # ventiles of first-hour reposts, cut points from untreated and treated posts together
    f1 = P.cum0[:, 4].astype(float)
    cuts = np.unique(np.quantile(f1[np.concatenate([U, T])], np.arange(1, 20) / 20))
    vU, vT = np.searchsorted(cuts, f1[U], side="right"), np.searchsorted(cuts, f1[T], side="right")
    pools = [P.delay_h[T][vT == v] for v in range(len(cuts) + 1)]
    vT_all = np.searchsorted(cuts, f1[T_all], side="right")
    pools_all = [P.delay_h[T_all][vT_all == v] for v in range(len(cuts) + 1)]  # all real delays, including late notes
    n_draws = {"main": 10, "iid": 10, "fixed": 1, "scaled": 5, "matched_all": 5, "h24": 5}[what]  # fixed delays have no randomness
    n_boot = 100
    out, t0 = [], time.time()
    configs = {"main": [("matched", None)], "iid": [("iid", None)], "fixed": [("fixed", h) for h in [1, 2, 4, 8, 16, 24]],
               "scaled": [("scaled", sc) for sc in [0.25, 0.5, 2.0]], "matched_all": [("matched_all", None)], "h24": [("matched", None)]}[what]
    for mode, val in configs:
        ptsA, bootA, descA, ptsB, bootB, descB, ptsA2, bootA2 = [], [], [], [], [], [], [], []
        for d in range(n_draws):
            seed = CFG["seed"] + 1000 * d
            if mode in ("matched", "scaled", "matched_all"):
                tau = np.empty(len(U))
                for v in range(len(pools)):
                    m = vU == v
                    src = pools_all[v] if mode == "matched_all" else pools[v]
                    tau[m] = rng.choice(src, m.sum())
                if mode == "scaled":  # what if every note arrived val times later or earlier
                    tau = np.minimum(tau * val, 35.9)
            elif mode == "iid":
                tau = rng.choice(P.delay_h[T], len(U))
            else:
                tau = np.full(len(U), float(val))
            k = to_bin(tau, H)
            X, N, vel, R = P.at(U, k, H)
            VU = N + R  # size within the horizon
            sc = {"random": rng.random(len(U)), "size_so_far": N, "followers": P.logfol[U], "oracle_virality": VU, "velocity": vel,
                  "pred_virality": crossfit(X, VU, seed), "pred_remaining": crossfit(X, R, seed), "oracle_remaining": R}
            sc["pred_virality_minus_N"] = np.maximum(np.expm1(sc["pred_virality"]) - N, 0.0)  # derived remaining-spread rule
            allidx = np.arange(len(U))
            ptsA.append(metrics(sc, R, allidx, rng)); descA.append(describe(VU, N, R, rng))
            rho_t = rho_of_delay(tau)
            sc2 = {k_: v_ for k_, v_ in sc.items() if k_ != "oracle_remaining"}
            sc2["pred_remaining_x_rho"] = np.expm1(sc["pred_remaining"]) * rho_t
            if what == "main":
                ptsA2.append(metrics(sc2, rho_t * R, allidx, rng))
            for b in range(n_boot):
                bi = rng.choice(len(U), len(U))
                bootA.append(metrics(sc, R, bi, rng))
                if what == "main":
                    bootA2.append(metrics(sc2, rho_t * R, bi, rng))
            if what in ("main", "h24"):  # Part B: models trained on untreated posts, applied to treated posts at their real delays
                XT, NT, velT, RT = P.at(T, Tk, H)
                scT = {"random": rng.random(len(T)), "size_so_far": NT, "followers": P.logfol[T], "observed_final_size": NT + RT, "velocity": velT,
                       "pred_virality": fit(X, VU, seed).predict(XT), "pred_remaining": fit(X, R, seed).predict(XT), "oracle_remaining": RT}
                scT["pred_virality_minus_N"] = np.maximum(np.expm1(scT["pred_virality"]) - NT, 0.0)
                ptsB.append(metrics(scT, RT, np.arange(len(T)), rng)); descB.append(describe(NT + RT, NT, RT, rng))
                for b in range(n_boot):
                    bootB.append(metrics(scT, RT, rng.choice(len(T), len(T)), rng))
            print(mode, val, d, round(time.time() - t0), flush=True)
        out.append(summarise(ptsA, bootA, descA, {"part": "A_untreated_semi_synthetic", "mode": mode, "value": val, "horizon_h": H / 4, "n": int(len(U)), "n_draws": n_draws, "n_boot": n_boot}))
        if what == "main":
            out.append(summarise(ptsA2, bootA2, descA, {"part": "A_untreated_delay_dependent_rho", "mode": mode, "value": val, "horizon_h": H / 4, "n": int(len(U)), "n_draws": n_draws, "n_boot": n_boot, "rho_steps": RHO_STEPS}))
        if ptsB:
            e = {"part": "B_treated_observed", "mode": "real_delays", "value": None, "horizon_h": H / 4, "n": int(len(T)), "n_draws": n_draws, "n_boot": n_boot,
                 "spearman_delay_vs_first_hour_reposts": float(np.corrcoef(np.argsort(np.argsort(P.delay_h[T])), np.argsort(np.argsort(f1[T])))[0, 1])}
            out.append(summarise(ptsB, bootB, descB, e))
        json.dump(out, open(os.path.join(RES, f"x_{what}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
