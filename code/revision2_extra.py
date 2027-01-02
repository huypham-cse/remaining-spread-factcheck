"""Second-round diagnostics not covered by x_effects.py; aggregate outputs only.

Uses the refreshed estimator of revision_analysis.py (forecast on a random half of never-displayed
posts, 20 donors from the other half, regression correction) and adds:
  bounded     : the same estimate with negative corrected counterfactuals set to zero;
  topic       : matching within cells of the imbalanced topic indicators (politics, science), with
                log account age added to the matching features; balance after matching is reported;
  benchmark   : observed-covariate benchmark for the hidden-bias parameter b. Each group of matching
                features is dropped in turn and b_G = 1 - mean R0_G / mean R0 is recorded, i.e. the
                shift in the counterfactual mean that omitting an observed group would cause. The
                tipping value b* (the estimate itself) is then compared with the largest |b_G|;
  aipw_block  : creation-week block percentile interval for the cross-fitted augmented ATT, with the
                nuisance models held fixed (conditional on their fits; not a full-pipeline interval).
Run: OMP_NUM_THREADS=4 python revision2_extra.py   ->  results/revision2_extra.json
"""
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

from core import CFG, PROC, RES
from revision_analysis import counterfactual, fit_remaining, load, ratio, interval
from x_effects import match_features
from x_queue import _ts

ROOT = Path(__file__).resolve().parents[1]
SEED = CFG["seed"] + 910
K = 20
GROUPS = {"followers": [6], "recent_trajectory": [0, 1, 2], "long_trajectory": [3, 4, 5]}


def match(p, donors, targets, kk, cols, extra=None, strata=None, count=K):
    """Nearest donors on selected standardised matching columns (plus optional extra columns),
    within each display bin and, if given, within strata cells. No fallback to ineligible donors."""
    M = np.full((len(targets), count), -1, int)
    for k in np.unique(kk):
        sel = np.flatnonzero(kk == k)
        d_all = donors[np.ceil(p.flag_h[donors] * 4) <= k]
        cells = [None] if strata is None else np.unique(strata[targets[sel]])
        for c in cells:
            s_ = sel if c is None else sel[strata[targets[sel]] == c]
            d = d_all if c is None else d_all[strata[d_all] == c]
            if len(s_) == 0:
                continue
            if len(d) < count:
                d = d_all  # too few donors in the cell: fall back to the bin, recorded below
                fallback_cells.append(int(k))
            xd = match_features(p.cum0, d, np.full(len(d), k), p.logfol)[:, cols]
            xt = match_features(p.cum0, targets[s_], np.full(len(s_), k), p.logfol)[:, cols]
            if extra is not None:
                xd = np.column_stack([xd, extra[d]]); xt = np.column_stack([xt, extra[targets[s_]]])
            mu, sd = xd.mean(0), xd.std(0) + 1e-9
            nn = NearestNeighbors(n_neighbors=count).fit((xd - mu) / sd)
            _, ii = nn.kneighbors((xt - mu) / sd)
            M[s_] = d[ii]
    return M


fallback_cells = []


def deciles(score, n):
    order = np.argsort(-score, kind="stable"); dec = np.empty(n, int); dec[order] = (np.arange(n) * 10) // n
    return dec


def dec_ratios(Y, R0, dec, top=7):
    return [float(1 - Y[dec == d].sum() / R0[dec == d].sum()) for d in range(top)]


def smd(xt, xd, xu):
    sd = np.sqrt((np.nanvar(xt) + np.nanvar(xu)) / 2)
    return float((np.nanmean(xt) - np.nanmean(xd)) / sd) if sd > 0 else None


def main():
    t0 = time.time()
    p, z = load(); rng = np.random.default_rng(CFG["seed"])
    u = np.flatnonzero((p.group == "untreated") & (p.flag_h < 36)); h = rng.random(len(u)) < .5
    h1, h2 = u[h], u[~h]; m, sm = fit_remaining(p, h1, rng)
    T = np.flatnonzero(p.group == "treated"); k = np.floor(p.delay_h[T] * 4).astype(int)
    ok = (k >= 8) & (k <= 132) & (np.ceil(p.flag_h[T] * 4) <= k); T, k = T[ok], k[ok]
    Y = p.V[T] - p.cum0[T, k]
    allcols = list(range(7))
    M0 = match(p, h2, T, k, allcols)
    R0, mt, _ = counterfactual(p, m, sm, M0, T, k)
    score = m.predict(p.at(T, k)[0]); dec = deciles(score, len(T))
    rho = ratio(Y, R0)
    out = {"n": int(len(T)), "rho_refreshed": rho, "deciles_refreshed": dec_ratios(Y, R0, dec)}
    print("refreshed", round(rho, 4), round(time.time() - t0), flush=True)

    # bounded negatives
    Rb = np.maximum(R0, 0)
    out["bounded"] = {"n_negative": int((R0 < 0).sum()), "rho": ratio(Y, Rb), "deciles": dec_ratios(Y, Rb, dec),
                      "rho_excluding_negative": ratio(Y[R0 >= 0], R0[R0 >= 0])}

    # topic-aware matching
    tf = pd.read_parquet(ROOT / "data/raw/chuai_osf/tweet_feature_data.parquet").set_index("tweet_id").reindex(z["ids"])
    pol = tf["tweet_topic_is_politics"].to_numpy(float); sci = tf["tweet_topic_is_science"].to_numpy(float)
    age = np.log1p(tf["user_account_age_days"].to_numpy(float))
    strata = (np.nan_to_num(pol) * 2 + np.nan_to_num(sci)).astype(int)
    age_f = np.nan_to_num(age, nan=np.nanmedian(age))
    Mt = match(p, h2, T, k, allcols, extra=age_f[:, None], strata=strata)
    Rt, _, _ = counterfactual(p, m, sm, Mt, T, k)
    control = np.empty(len(T), int)
    for a in np.unique(k):
        ix = np.flatnonzero(k == a); d = h2[np.ceil(p.flag_h[h2] * 4) <= a]; control[ix] = rng.choice(d, len(ix))
    bal = {}
    for name, f in [("politics", pol), ("science", sci), ("log_account_age", age)]:
        bal[name] = {"smd_main": smd(f[T], f[M0].ravel(), f[control]), "smd_topic_matched": smd(f[T], f[Mt].ravel(), f[control])}
    out["topic_matched"] = {"strata": "politics x science cells, log account age added to matching features",
                            "rho": ratio(Y, Rt), "deciles": dec_ratios(Y, Rt, dec), "balance": bal,
                            "n_fallback_bins": len(set(fallback_cells))}
    print("topic", round(out["topic_matched"]["rho"], 4), bal, round(time.time() - t0), flush=True)

    # observed-covariate benchmark for b
    bench = {}
    for g, drop in GROUPS.items():
        cols = [c for c in allcols if c not in drop]
        Mg = match(p, h2, T, k, cols)
        Rg, _, _ = counterfactual(p, m, sm, Mg, T, k)
        bench[g] = {"rho_without": ratio(Y, Rg), "b_G": float(1 - Rg.mean() / R0.mean())}
        print("bench", g, bench[g], round(time.time() - t0), flush=True)
    bench["add_topic_and_age"] = {"rho_with": out["topic_matched"]["rho"], "b_G": float(1 - Rt.mean() / R0.mean())}
    bmax = max(abs(v["b_G"]) for v in bench.values())
    out["benchmark"] = {"groups": bench, "tipping_b": rho, "max_abs_b_G": bmax, "tipping_over_max": float(rho / bmax) if bmax > 0 else None,
                        "definition": "b_G is the relative change in the mean corrected counterfactual when an observed covariate group is "
                                      "dropped from (or, for topic and age, added to) matching. A hidden confounder as strong as the strongest "
                                      "observed group would move the counterfactual mean by about b_G; erasing the effect needs b = tipping_b."}

    # AIPW with a creation-week block interval (nuisance fits held fixed)
    fields = {"first_note_hours": p.flag_h, "log1p_user_following_count": np.log1p(tf["user_following_count"].to_numpy(float)),
              "log1p_user_account_age_days": age}
    for col in ["tweet_topic_is_economy", "tweet_topic_is_health", "tweet_topic_is_politics", "tweet_topic_is_science"]:
        fields[col] = tf[col].to_numpy(float)
    C = u.copy(); kc = np.empty(len(C), int)
    for i, fl in enumerate(np.ceil(p.flag_h[C] * 4).astype(int)):
        eligible = k[k >= fl]; kc[i] = rng.choice(eligible) if len(eligible) else -1
    C, kc = C[kc >= 0], kc[kc >= 0]
    rows = np.r_[T, C]; ages = np.r_[k, kc]; A = np.r_[np.ones(len(T)), np.zeros(len(C))]
    X = np.column_stack([p.at(rows, ages)[0]] + [fields[f][rows] for f in fields])
    YY = p.V[rows] - p.cum0[rows, ages]; prop = np.empty(len(rows)); mu = np.empty(len(rows))
    for tr, te in StratifiedKFold(3, shuffle=True, random_state=SEED).split(X, A):
        clf = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15, min_samples_leaf=100, random_state=SEED).fit(X[tr], A[tr])
        reg = HistGradientBoostingRegressor(loss="poisson", max_iter=150, max_leaf_nodes=15, min_samples_leaf=100, random_state=SEED).fit(X[tr[A[tr] == 0]], YY[tr[A[tr] == 0]])
        prop[te] = clf.predict_proba(X[te])[:, 1]; mu[te] = reg.predict(X[te])
    weeks = (z["created_s"][rows] - _ts("2022-12-26T00:00:00")) // (7 * 86400)
    _, w = np.unique(weeks, return_inverse=True); nw = w.max() + 1
    br = np.random.default_rng(SEED); boot = br.integers(nw, size=(2000, nw))
    out["aipw_block"] = []
    for clip in (.01, .025, .05):
        e = np.clip(prop, clip, 1 - clip); odds = e / (1 - e)
        yT = np.bincount(w, weights=A * YY, minlength=nw)
        cf = np.bincount(w, weights=A * mu + (1 - A) * odds * (YY - mu), minlength=nw)
        point = float(1 - yT.sum() / cf.sum())
        rb = 1 - yT[boot].sum(1) / cf[boot].sum(1)
        out["aipw_block"].append({"clip": clip, "rho": point, "block_interval": interval(rb), "n_blocks": int(nw),
                                  "scope": "nuisance models fixed; creation-week blocks resampled jointly for treated and controls"})
        print("aipw", clip, round(point, 4), [round(x, 4) for x in interval(rb)], round(time.time() - t0), flush=True)

    out["provenance"] = {"seed": SEED, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         "versions": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__},
                         "panel_sha256": hashlib.sha256((Path(PROC) / "x_panel.npz").read_bytes()).hexdigest(),
                         "runtime_s": round(time.time() - t0)}
    (Path(RES) / "revision2_extra.json").write_text(json.dumps(out, indent=1))
    print("ALL_DONE", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
