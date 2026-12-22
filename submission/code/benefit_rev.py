"""Value measured by estimated note benefit instead of assumed remaining spread (non-circular check of RQ1-RQ3).
Posts: X posts whose note was displayed within 36 h, reviewed at their actual display time. Benefit of each post:
estimated reposts the displayed note averted, (cf[H] - cf[k]) - (obs[H] - obs[k]), with the no-note counterfactual path
cf from 20 matched never-displayed donors and a cross-fitted regression-corrected total (archived
x_noted_cf_rerun.npz; the correction model is independent of the ranking models here). Ranking models are trained only on
never-displayed posts at sampled ages (main design), so treated outcomes never enter training. We report, at each
budget, the share of the maximum averted total captured (oracle-normalized) and averted reposts per checked post,
with 1,000 post-resampling intervals for fixed scores.
Usage: python benefit_rev.py [--draws D]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
import argparse
import numpy as np
from common import ART, learner, oracle_value, pct, save, Timer, BUDGETS
from x_rev import panel, draw_tau
from x_experiment import to_bin, NB


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--draws", type=int, default=3); ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--path", default="cf_cum", choices=["cf_cum", "cf_cum_plain", "cf_cum_single"]); a = ap.parse_args()
    T = Timer(); P = panel()
    z = np.load(ART / "results/rerun-20261011/x_noted_cf_rerun.npz"); assert str(z["path_mu"]) == "gbm_xfit"
    rows, k = z["rows"], z["k_display"]; cf = z[a.path].astype(float); ii = np.arange(len(rows))
    assert np.all(P.group[rows] == "treated") and np.abs(P.cum0[rows][ii, k] - cf[ii, k]).max() == 0
    obs = P.cum0[rows].astype(float)
    benefit = (cf[:, NB] - cf[ii, k]) - (obs[:, NB] - obs[ii, k]); cf_rem = cf[:, NB] - cf[ii, k]
    Xt, Nt, velt, _ = P.at(rows, k)
    two = np.array([1, 3]); n = len(P.U); scores = []
    for d in range(a.draws):
        rng = np.random.default_rng([a.seed, d]); kk = to_bin(draw_tau(P, rng, np.arange(n))); X, N, vel, R = P.at(P.U, kk); V = N + R
        fit = lambda y, cols=slice(None), **kw: learner(a.seed + d, **kw).fit(X[:, cols], y)
        s = {"Predicted remaining": np.expm1(fit(np.log1p(R)).predict(Xt)),
             "Predicted final size": np.expm1(fit(np.log1p(V)).predict(Xt)),
             "Age + last hour (remaining)": np.expm1(fit(np.log1p(R), two).predict(Xt[:, two]))}
        s["Final size minus observed"] = s["Predicted final size"] - Nt  # the same forecast, no second model
        s["Poisson final size minus observed"] = fit(V, loss="poisson").predict(Xt) - Nt
        scores.append(s); print("draw", d, T(), flush=True)
    S = {r: np.mean([s[r] for s in scores], axis=0) for r in scores[0]}
    S.update({"Last-hour reposts": velt.astype(float), "Reposts so far": Nt.astype(float), "Counterfactual remaining (oracle-free)": cf_rem})
    rng = np.random.default_rng(a.seed); tie = rng.permutation(len(rows)); out = {}
    for q in BUDGETS:
        K = max(1, int(round(q * len(rows)))); c = {}
        for r, sc in S.items():
            top = np.lexsort((tie, -sc))[:K]
            c[r] = {"oracle_share": float(oracle_value(sc, benefit, q, tie)), "averted_per_post": float(benefit[top].mean())}
        boot = {"remaining_minus_final": [], "remaining_minus_last_hour": [], "converted_minus_final": []}
        for _ in range(a.n_boot if q == 0.1 else 0):
            b = rng.integers(0, len(rows), len(rows)); tb = rng.permutation(len(b))
            v = {r: oracle_value(S[r][b], benefit[b], q, tb) for r in ("Predicted remaining", "Predicted final size", "Last-hour reposts", "Final size minus observed")}
            boot["remaining_minus_final"].append(v["Predicted remaining"] - v["Predicted final size"])
            boot["remaining_minus_last_hour"].append(v["Predicted remaining"] - v["Last-hour reposts"])
            boot["converted_minus_final"].append(v["Final size minus observed"] - v["Predicted final size"])
        out[str(q)] = {"rules": c, "intervals": {k_: pct(np.array(v_)) for k_, v_ in boot.items() if v_}}
        print(q, {r: round(100 * v["oracle_share"], 1) for r, v in c.items()}, flush=True)
    age_h = k / 4.0
    strata = {}
    for nm, m in (("display < 6 h", age_h < 6), ("display 6-12 h", (age_h >= 6) & (age_h < 12)), ("display >= 12 h", age_h >= 12)):
        tm = np.random.default_rng(a.seed + 7).permutation(int(m.sum()))
        strata[nm] = {"n": int(m.sum()), **{r: float(oracle_value(S[r][m], benefit[m], 0.1, tm)) for r in S}}
        idx_m = np.where(m)[0]; bs = []
        for _ in range(300):  # post resamples within the stratum, scores fixed
            bb = rng.choice(idx_m, len(idx_m)); tb = rng.permutation(len(bb))
            bs.append(oracle_value(S["Predicted remaining"][bb], benefit[bb], 0.1, tb) - oracle_value(S["Predicted final size"][bb], benefit[bb], 0.1, tb))
        strata[nm]["gap_ci"] = pct(np.array(bs))
        strata[nm]["observed_share_median"] = float(np.median(Nt[m] / np.maximum(cf[m, NB], 1)))
        print(nm, strata[nm]["n"], {r: round(100 * strata[nm][r], 1) for r in ("Predicted remaining", "Predicted final size", "Final size minus observed", "Age + last hour (remaining)", "Last-hour reposts")}, flush=True)
    # seven finer display-delay bins (10% budget inside each bin) and, on held-out never-displayed posts reviewed at
    # the same ages, the error-to-remaining ratio of the Poisson final-size forecast used for subtraction
    rng_h = np.random.default_rng([a.seed, 99]); kk = to_bin(draw_tau(P, rng_h, np.arange(n))); Xh, Nh, _, Rh = P.at(P.U, kk)
    half = rng_h.random(n) < 0.5; Vt = (Nh + Rh)
    Vh = np.expm1(learner(a.seed).fit(Xh[half], np.log1p(Vt[half])).predict(Xh[~half]))
    Vp = learner(a.seed, loss="poisson").fit(Xh[half], Vt[half]).predict(Xh[~half])
    err = np.abs(Vh - Vt[~half]) / np.maximum(Rh[~half], 1); errp = np.abs(Vp - Vt[~half]) / np.maximum(Rh[~half], 1); ah = kk[~half] / 4.0; fine = []
    ratio_all = {"same_forecast": float(np.median(err)), "poisson": float(np.median(errp))}
    for lo, hi in ((0, 3), (3, 6), (6, 9), (9, 12), (12, 18), (18, 24), (24, 37)):
        m = (age_h >= lo) & (age_h < hi); tm = np.random.default_rng(a.seed + 11).permutation(int(m.sum())); mh = (ah >= lo) & (ah < hi)
        fine.append({"lo": lo, "hi": hi, "n": int(m.sum()), **{r: float(oracle_value(S[r][m], benefit[m], 0.1, tm)) for r in S},
                     "observed_share_median": float(np.median(Nt[m] / np.maximum(cf[m, NB], 1))),
                     "error_to_remaining": float(np.median(err[mh])), "error_to_remaining_poisson": float(np.median(errp[mh])), "n_heldout": int(mh.sum())})
        print(lo, hi, fine[-1]["n"], {r: round(100 * fine[-1][r], 1) for r in ("Predicted remaining", "Predicted final size", "Final size minus observed", "Poisson final size minus observed", "Age + last hour (remaining)", "Last-hour reposts")}, round(fine[-1]["error_to_remaining"], 2), round(fine[-1]["error_to_remaining_poisson"], 2), flush=True)
    save("benefit.json" if a.path == "cf_cum" else f"benefit_{a.path}.json", {"path": a.path, "seed": a.seed, "draws": a.draws, "n_posts": int(len(rows)), "median_display_h": float(np.median(age_h)),
                          "averted_share": float(benefit.sum() / cf_rem.sum()), "budgets": out, "display_age_strata_10pct": strata, "display_fine_bins_10pct": fine, "error_to_remaining_all": ratio_all, "n_boot": a.n_boot, "seconds": T(),
                          "note": "benefit = estimated reposts averted by the displayed note (cross-fitted bias-corrected counterfactual); oracle_share uses the same benefit as gain"})
    print(out["0.1"]["intervals"])


if __name__ == "__main__":
    main()
