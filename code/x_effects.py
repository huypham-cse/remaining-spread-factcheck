"""Estimated note effects on noted X posts, and whether they scale with predicted remaining spread.

Identification (stated in the paper). For each noted post with display time in the 36-hour panel,
the counterfactual reposts after display are the mean, over K nearest donors, of the reposts after
the same age, where donors are untreated posts (a misleading-class note was written by that age but
no note was ever displayed) matched on their repost trajectory up to that age and on followers.
Assumptions: (A1) given the matched pre-display trajectory and followers, the post-display reposts
that a noted post would have had without the note equal those of its donors in expectation
(no unobserved confounding of display with future spread); (A2) no anticipation before display;
(A3) no interference between posts (a note on one post does not change donors' reposts).
This follows the donor-pool idea of Slaughter et al. (synthetic control with posts whose notes were
proposed but never shown), with nearest-neighbour matching instead of weights.

Estimators. Plain donor mean; ratio-scaled donor mean; and the regression bias-corrected estimator
of Abadie and Imbens (donor outcome + mu(target) - mu(donor)) with three correction models mu, all
fitted on untreated posts of half H1 while donors come from half H2:
  gbm      the forecast model that also produces the R-hat ranking score (fitted on all of H1);
  gbm_xfit H1 is split in two: the ranking scores come from models fitted on H1a (seed 1) and mu from a
           model fitted on H1b (seed 2), so score and correction share no training post and no seed;
  linear   ridge regression of log1p(remaining reposts) on the seven matching features and log age.

Checks: (i) a placebo that applies the identical procedure to untreated posts with pseudo-display
times drawn from the real delays (true effect zero); (ii) in-time placebos: match one (two) hours
before display and estimate the "effect" on the hour before display (the hour before that), plain and
bias-corrected with a one-hour-ahead increment forecast; (iii) a constant-ratio test: slope of the
decile ratio Delta/R0 on the R-hat decile index with a joint bootstrap; (iv) Otsu-Rai bootstrap that
resamples treated posts and donors as units with the match multiplicities held fixed (matches and
forecasts are not refitted inside it); (v) split-sample replication that refits forecasts and
reconstructs the donor pool and the matches for N_SPLITS random H1/H2 splits (x_effects_splits.json);
(vi) sensitivity: E-value for the post-display rate ratio and a multiplicative hidden-bias sweep;
(vii) trimmed and log-scale robustness; (viii) alternative estimands and samples for comparison with
published difference-in-differences estimates.

Tests: estimated effect by decile of each score at display; share of all estimated averted reposts
captured by the top q of noted posts under each rule, with paired bootstrap differences over posts.
Also writes the no-note counterfactual trajectories of noted posts for the queue replay, in three
variants (bias-corrected endpoint with the donors' time profile, plain donor mean, single donor).
"""
import json, os, sys, time
import numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from core import CFG, PROC, RES
from x_experiment import Panel, NB
from x_queue import training_rows, learner

K = 20
QS = [0.05, 0.1, 0.2]
N_BOOT = 1000
K_MIN, K_MAX = 8, 132  # display between 2 h and 33 h after creation
N_SPLITS = 10
PATH_MU = os.environ.get("PATH_MU", "gbm_xfit")  # correction model used for the queue's counterfactual paths
SMOKE = bool(os.environ.get("SMOKE"))
RULES = ["random", "followers", "size_so_far", "pred_virality", "pred_virality_pois_minus_N", "velocity", "pred_remaining"]


def match_features(cum, rows, k, logfol):
    g = lambda kk: cum[rows, np.clip(kk, 0, NB)].astype(float)
    cols = [np.log1p(g(k - j)) for j in (0, 2, 4, 8, 16)] + [np.log1p(g(k // 2)), logfol[rows]]
    return np.column_stack(cols)


def match(cum, logfol, flag_bin, donors_all, targets, k_t, exclude_self):
    """K nearest eligible donors per target, matched at the target's bin among donors whose first
    misleading note had been written by that bin. Returns (n, K) donor rows and the mean distance."""
    M = np.full((len(targets), K), -1, int); dist = np.full(len(targets), np.nan)
    for k in np.unique(k_t):
        sel = np.where(k_t == k)[0]
        D = donors_all[flag_bin[donors_all] <= k]
        if len(D) < K + 1:
            D = donors_all
        Xd = match_features(cum, D, np.full(len(D), k), logfol)
        mu, sd = Xd.mean(0), Xd.std(0) + 1e-9
        nn = NearestNeighbors(n_neighbors=K + 1).fit((Xd - mu) / sd)
        dd, ii = nn.kneighbors((match_features(cum, targets[sel], np.full(len(sel), k), logfol) - mu) / sd)
        for r, j in enumerate(sel):
            idx = ii[r]
            if exclude_self:
                idx = idx[D[idx] != targets[j]]
            M[j] = D[idx[:K]]; dist[j] = dd[r][:K].mean()
    return M, dist


def mu_values(mu_fn, M, targets, k_t):
    muT = np.empty(len(targets)); muD = np.empty(M.shape)
    for k in np.unique(k_t):
        sel = np.where(k_t == k)[0]
        muT[sel] = mu_fn(targets[sel], k)
        uniq, inv = np.unique(M[sel].ravel(), return_inverse=True)
        muD[sel] = mu_fn(uniq, k)[inv].reshape(len(sel), K)
    return muT, muD


def estimates(cum, V, M, targets, k_t, kind, mu_fn=None):
    """Counterfactual remaining reposts R0 from the matches. kind: plain, scaled or bc (needs mu_fn).
    Returns R0 and, for bc, (muT, muD) for the unit bootstrap (zeros for plain)."""
    Rd = (V[M] - cum[M, k_t[:, None]]).astype(float)
    if kind == "plain":
        return Rd.mean(1), np.zeros(len(targets)), np.zeros(M.shape)
    if kind == "scaled":
        return (Rd * (1 + cum[targets, k_t])[:, None] / (1 + cum[M, k_t[:, None]])).mean(1), None, None
    muT, muD = mu_values(mu_fn, M, targets, k_t)
    return Rd.mean(1) + muT - muD.mean(1), muT, muD


def counterfactual_paths(cum, M, targets, k_t, R0=None, single_rng=None):
    """Counterfactual cumulative trajectory without a note: observed up to bin k, then the target's own
    count at k plus the donors' mean increment after k. With R0 given, the mean increment profile is
    rescaled so that its endpoint equals R0 (bias-corrected endpoint, donors' time profile; R0 < 0 is
    set to 0 and the rescaling factor is capped at 10). With single_rng, one randomly drawn donor."""
    out = cum[targets].astype(np.float64).copy()
    n_neg = n_cap = 0
    for k in np.unique(k_t):
        sel = np.where(k_t == k)[0]
        for j in sel:
            d = M[j]
            if single_rng is not None:
                d = d[single_rng.integers(0, K)][None]
            inc = (cum[d, k:] - cum[d, k][:, None]).mean(0)
            if R0 is not None:
                tot = inc[-1]
                if tot > 0:
                    f = max(R0[j], 0.0) / tot
                    n_neg += R0[j] < 0; n_cap += f > 10
                    inc = inc * min(f, 10.0)
            out[j, k:] = cum[targets[j], k] + inc
    return out, int(n_neg), int(n_cap)


def pretrend(cum, logfol, flag_bin, donors_all, targets, k_t, exclude_self, back, muW_fn=None):
    """In-time placebo: match `back` bins before display and compare the reposts of the following hour
    (four bins) with the donors, plain and (if muW_fn) bias-corrected with a one-hour-ahead forecast."""
    km = k_t - back
    obs = (cum[targets, km + 4] - cum[targets, km]).astype(float)
    M, _ = match(cum, logfol, flag_bin, donors_all, targets, km, exclude_self)
    inc = (cum[M, (km + 4)[:, None]] - cum[M, km[:, None]]).astype(float)
    plain = inc.mean(1)
    if muW_fn is None:
        return obs, plain, None, M, None, None
    muT, muD = mu_values(muW_fn, M, targets, km)
    return obs, plain, plain + muT - muD.mean(1), M, muT, muD


def scores_at(P, mods, rows, k, fol):
    X, N, vel, _ = P.at(rows, k)
    mR, mV, mVp = mods
    return {"random": np.random.default_rng(CFG["seed"]).random(len(rows)), "followers": fol[rows], "size_so_far": N,
            "pred_virality": mV.predict(X), "pred_virality_pois_minus_N": mVp.predict(X) - N, "velocity": vel,
            "pred_remaining": mR.predict(X)}, N


def deciles_of(s, n, tie):
    order = np.argsort(-(s + tie * (np.abs(s).max() + 1)), kind="stable")
    dec = np.empty(n, int); dec[order] = (np.arange(n) * 10) // n  # 0 = highest score
    return order, dec


def slope_stats(ratios_point, ratios_boot, top):
    """OLS slope of the decile ratio on the decile index (percentage points per decile) over deciles 1..top,
    with percentile CI and two-sided bootstrap p-value for slope = 0, and the contrast decile 1 - decile top."""
    d = np.arange(1, top + 1, dtype=float)
    sl = lambda r: np.polyfit(d, 100 * np.asarray(r)[:top], 1)[0]
    pt = sl(ratios_point); bs = np.array([sl(r) for r in ratios_boot])
    p = 2 * min(float(np.mean(bs <= 0)), float(np.mean(bs >= 0)))
    c = 100 * (np.asarray(ratios_point)[0] - np.asarray(ratios_point)[top - 1])
    cb = 100 * (np.asarray(ratios_boot)[:, 0] - np.asarray(ratios_boot)[:, top - 1])
    return {"slope_pp_per_decile": float(pt), "slope_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p_two_sided": float(min(1.0, p)),
            "contrast_d1_minus_dtop_pp": float(c), "contrast_ci": [float(np.percentile(cb, 2.5)), float(np.percentile(cb, 97.5))]}


def analyse(delta, R0, sc, rng, n_boot=N_BOOT):
    n = len(delta)
    boots = rng.integers(0, n, (n_boot, n))
    res = {"n": int(n), "rho_hat": float(delta.sum() / R0.sum()),
           "mean_delta": float(delta.mean()), "mean_R0": float(R0.mean())}
    rb = delta[boots].sum(1) / R0[boots].sum(1)
    res["rho_hat_ci"] = [float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))]
    mb = delta[boots].mean(1)
    res["mean_delta_ci"] = [float(np.percentile(mb, 2.5)), float(np.percentile(mb, 97.5))]
    tie = rng.random(n) * 1e-9
    res["deciles"], res["capture"], res["paired"] = {}, {}, {}
    top = {}
    for name, s in sc.items():
        order, dec = deciles_of(s, n, tie)
        rows = []
        for d in range(10):
            m = dec == d
            bb = rng.integers(0, m.sum(), (300, m.sum()))
            dd, rr = delta[m], R0[m]
            rows.append({"mean_delta": float(dd.mean()), "mean_R0": float(rr.mean()), "rho": float(dd.sum() / rr.sum()),
                         "mean_delta_ci": [float(np.percentile(dd[bb].mean(1), 2.5)), float(np.percentile(dd[bb].mean(1), 97.5))],
                         "rho_ci": [float(np.percentile(dd[bb].sum(1) / rr[bb].sum(1), 2.5)), float(np.percentile(dd[bb].sum(1) / rr[bb].sum(1), 97.5))]})
        res["deciles"][name] = rows
        if name == "pred_remaining":
            # constant-ratio test with a joint bootstrap over posts (all deciles from the same resample)
            rb_dec = np.column_stack([(delta * (dec == d))[boots].sum(1) / (R0 * (dec == d))[boots].sum(1) for d in range(7)])
            pts = [r["rho"] for r in rows]
            res["trend"] = {f"top{t}": slope_stats(pts, rb_dec, t) for t in (5, 7)}
            res["dec_pred_remaining"] = dec
        for q in QS:
            kq = int(round(q * n))
            ind = np.zeros(n); ind[order[:kq]] = 1.0
            top[(name, q)] = ind
            val = (delta * ind).sum() / kq  # estimated averted reposts per treated post
            vb = (delta[boots] * ind[boots]).sum(1) / kq
            res["capture"][f"{name}@{q}"] = {"averted_per_post": float(val), "lo": float(np.percentile(vb, 2.5)), "hi": float(np.percentile(vb, 97.5)),
                                             "share_of_total": float((delta * ind).sum() / delta.sum()) if delta.sum() != 0 else None}
    res["top_indicators"] = {f"{a}@{q}": v for (a, q), v in top.items()}
    for a, b in [("pred_remaining", "pred_virality"), ("pred_remaining", "size_so_far"), ("pred_remaining", "velocity"),
                 ("pred_remaining", "pred_virality_pois_minus_N"), ("velocity", "size_so_far"), ("pred_virality", "size_so_far"),
                 ("pred_remaining", "random")]:
        for q in QS:
            kq = int(round(q * n))
            diff = (delta * (top[(a, q)] - top[(b, q)])).sum() / kq
            db = (delta[boots] * (top[(a, q)][boots] - top[(b, q)][boots])).sum(1) / kq
            res["paired"][f"{a}-{b}@{q}"] = {"mean": float(diff), "lo": float(np.percentile(db, 2.5)), "hi": float(np.percentile(db, 97.5))}
    # within-stratum contrasts: stratify on one score's deciles, split each stratum at the median of
    # another score, and average (high half minus low half) of the estimated effect over strata
    res["strat"] = {}; res["strat_weights"] = {}
    for strat, split in [("pred_virality", "pred_remaining"), ("pred_remaining", "pred_virality"), ("size_so_far", "pred_remaining"),
                         ("pred_remaining", "size_so_far"), ("velocity", "pred_remaining"), ("pred_remaining", "velocity")]:
        a_, b_ = sc[strat], sc[split]
        dec = np.minimum((np.argsort(np.argsort(a_ + tie)) * 10) // n, 9)
        hi = np.zeros(n, bool)
        for d in range(10):
            m = np.where(dec == d)[0]
            hi[m[b_[m] > np.median(b_[m])]] = True
        def contrast(ix):
            vals = []
            for d in range(10):
                m = ix[dec[ix] == d]
                h, l = m[hi[m]], m[~hi[m]]
                if len(h) and len(l):
                    vals.append(delta[h].mean() - delta[l].mean())
            return float(np.mean(vals))
        pt = contrast(np.arange(n))
        bs = [contrast(rng.integers(0, n, n)) for _ in range(300)]
        res["strat"][f"{split}|{strat}"] = {"mean": pt, "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}
        w = np.zeros(n)  # fixed weights reproducing the point contrast, for the unit bootstrap
        for d in range(10):
            m = dec == d
            h, l = m & hi, m & ~hi
            if h.any() and l.any():
                w[h] = 1.0 / (10 * h.sum()); w[l] = -1.0 / (10 * l.sum())
        res["strat_weights"][f"{split}|{strat}"] = w
    from scipy.stats import spearmanr
    res["spearman"] = {name: float(spearmanr(s, delta).statistic) for name, s in sc.items()}
    return res


def unit_bootstrap(res, Y, R0, muT, muD, M, rng, n_boot=N_BOOT):
    """Otsu-Rai bootstrap for the matching estimator: treated posts and donors are resampled as units
    (stratified, with replacement) while the match multiplicities are held fixed. Every statistic is a
    ratio of sums of per-unit contributions: treated post i contributes w_i (mu_i - Y_i) to the numerator
    and w_i mu_i to the denominator; donor j contributes sum_i w_i (Y_j^(k_i) - mu_j^(k_i))/K to both."""
    n = len(Y)
    Rd = R0[:, None] * 0 + (muD * 0)  # placeholder shape (n, K)
    Rd = (R0 - muT)[:, None] * 0 + (muD + 0)  # overwritten below
    # per-match donor term (Y_j - mu_j): recover from R0 = mean(Rd) + muT - mean(muD) is not unique; pass Rd explicitly
    raise NotImplementedError


def unit_bootstrap_terms(res, Y, muT, Rd_minus_muD, M, rng, n_boot=N_BOOT):
    n, Kk = M.shape
    uniq, inv = np.unique(M.ravel(), return_inverse=True)
    S = sparse.csr_matrix((Rd_minus_muD.ravel() / Kk, (np.repeat(np.arange(n), Kk), inv)), shape=(n, len(uniq)))
    ST = S.T.tocsr()
    nD = len(uniq)
    stats = {}
    weights = {"all": np.ones(n)}
    dec = res["dec_pred_remaining"]
    for d in range(7):
        weights[f"dec{d + 1}"] = (dec == d).astype(float)
    for r in RULES:
        weights[f"top10_{r}"] = res["top_indicators"][f"{r}@0.1"]
    for b in ["pred_virality", "size_so_far", "velocity", "pred_virality_pois_minus_N"]:
        weights[f"diff10_pred_remaining-{b}"] = res["top_indicators"]["pred_remaining@0.1"] - res["top_indicators"][f"{b}@0.1"]
    for nm, w in res["strat_weights"].items():
        weights[f"strat_{nm}"] = w
    names = list(weights)
    W = np.column_stack([weights[k] for k in names])            # n x S
    cT = W * (muT - Y)[:, None]; dT = W * muT[:, None]          # treated contributions
    cD = ST @ W                                                 # donor contributions (nD x S), same for num and den
    numA = np.zeros((n_boot, len(names))); denA = np.zeros((n_boot, len(names)))
    for b0 in range(0, n_boot, 100):
        bsz = min(100, n_boot - b0)
        mT = np.array([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(bsz)], float)
        mD = np.array([np.bincount(rng.integers(0, nD, nD), minlength=nD) for _ in range(bsz)], float)
        numA[b0:b0 + bsz] = mT @ cT + mD @ cD
        denA[b0:b0 + bsz] = mT @ dT + mD @ cD
    num0, den0 = cT.sum(0) + cD.sum(0), dT.sum(0) + cD.sum(0)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    j = {k: i for i, k in enumerate(names)}
    out = {"n_donors_used": int(nD), "donor_reuse_max": int(np.bincount(inv).max()), "donor_reuse_mean": float(n * Kk / nD)}
    out["rho_hat"] = {"point": float(num0[j["all"]] / den0[j["all"]]), "ci": ci(numA[:, j["all"]] / denA[:, j["all"]])}
    out["mean_delta"] = {"point": float(num0[j["all"]] / n), "ci": ci(numA[:, j["all"]] / n)}
    out["deciles_rho"] = {}
    rb = []
    for d in range(7):
        c = j[f"dec{d + 1}"]
        v = numA[:, c] / denA[:, c]; rb.append(v)
        out["deciles_rho"][str(d + 1)] = {"point": float(num0[c] / den0[c]), "ci": ci(v)}
    rb = np.column_stack(rb); pts = [num0[j[f"dec{d + 1}"]] / den0[j[f"dec{d + 1}"]] for d in range(7)]
    out["trend"] = {f"top{t}": slope_stats(pts, rb, t) for t in (5, 7)}
    kq = int(round(0.1 * n))
    out["capture10"] = {r: {"point": float(num0[j[f"top10_{r}"]] / kq), "ci": ci(numA[:, j[f"top10_{r}"]] / kq)} for r in RULES}
    out["paired10"] = {k[7:]: {"point": float(num0[j[k]] / kq), "ci": ci(numA[:, j[k]] / kq)} for k in names if k.startswith("diff10_")}
    out["strat"] = {k[6:]: {"point": float(num0[j[k]]), "ci": ci(numA[:, j[k]])} for k in names if k.startswith("strat_")}
    return out


def evalue(rr):
    """VanderWeele and Ding (2017) E-value for a risk (rate) ratio; protective ratios are inverted first."""
    r = 1.0 / rr if rr < 1 else rr
    return float(r + np.sqrt(r * (r - 1))) if r > 1 else 1.0


def sensitivity(delta, R0, res, res_plain_R0=None):
    """Multiplicative hidden bias: the counterfactual is (1+delta_b) R0. Reports the E-value for the rate
    ratio and the bias needed to erase the effect, the top-10 % rule differences and the top-half gradient."""
    R = R0 - delta
    rr = R.sum() / R0.sum()
    out = {"rate_ratio": float(rr), "evalue_point": evalue(rr), "evalue_ci_limit": evalue(1 - res["rho_hat_ci"][0])}
    out["delta_erasing_effect"] = float(R.sum() / R0.sum() - 1)
    top = res["top_indicators"]
    for b in ["pred_virality", "velocity", "size_so_far", "pred_virality_pois_minus_N"]:
        w = top["pred_remaining@0.1"] - top[f"{b}@0.1"]
        out[f"delta_erasing_diff10_vs_{b}"] = float((w * R).sum() / (w * R0).sum() - 1) if (w * R0).sum() != 0 else None
    dec = res["dec_pred_remaining"]
    r = lambda d: R[dec == d].sum() / R0[dec == d].sum()
    out["delta_top_decile_flattening_d1_to_d5"] = float(r(0) / r(4) - 1)
    out["delta_top_decile_flattening_d1_to_d2"] = float(r(0) / r(1) - 1)
    grid = [-0.3, -0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
    out["sweep"] = []
    for g in grid:
        R0g = (1 + g) * R0; dg = R0g - R
        rhos = [dg[dec == d].sum() / R0g[dec == d].sum() for d in range(5)]
        row = {"delta": g, "rho": float(dg.sum() / R0g.sum()), "slope5": float(np.polyfit(np.arange(1, 6), 100 * np.array(rhos), 1)[0])}
        for b in ["pred_virality", "velocity"]:
            w = top["pred_remaining@0.1"] - top[f"{b}@0.1"]
            row[f"diff10_vs_{b}"] = float((w * dg).sum() / round(0.1 * len(dg)))
        out["sweep"].append(row)
    if res_plain_R0 is not None:
        out["correction_ratio_top_decile"] = float(R0[dec == 0].mean() / res_plain_R0[dec == 0].mean())
    return out


def robustness(delta, R0, res):
    """Top-1 % trimmed (by R0) ratio and capture, and per-decile medians of log((1+R)/(1+R0))."""
    R = R0 - delta
    keep = R0 <= np.quantile(R0, 0.99)
    out = {"trim_rho": float(delta[keep].sum() / R0[keep].sum()), "trim_n": int(keep.sum())}
    kq = int(round(0.1 * keep.sum()))
    out["trim_capture10"] = {}
    for r_ in RULES:
        ind = res["top_indicators"][f"{r_}@0.1"][keep]
        out["trim_capture10"][r_] = float((delta[keep] * ind).sum() / max(ind.sum(), 1))
    dec = res["dec_pred_remaining"]
    lr = np.log1p(np.maximum(R, 0)) - np.log1p(np.maximum(R0, 0))
    out["log_median_change_by_decile"] = [float(np.exp(np.median(lr[dec == d])) - 1) for d in range(10)]
    out["log_mean_change_by_decile"] = [float(np.exp(np.mean(lr[dec == d])) - 1) for d in range(10)]
    return out


def estimands(delta, R0):
    """Alternative estimands on the same posts: repost-weighted ratio of sums (ours), post-weighted
    difference in log(1+reposts) (DiD on log counts), median per-post change, share of posts with R < R0."""
    R = R0 - delta
    lr = np.log1p(np.maximum(R, 0)) - np.log1p(np.maximum(R0, 0))
    return {"n": int(len(R)), "ratio_of_sums": float(delta.sum() / R0.sum()), "log_did": float(1 - np.exp(lr.mean())),
            "median_post_change": float(1 - np.exp(np.median(lr))), "share_posts_reduced": float((R < R0).mean()),
            "mean_R0": float(R0.mean()), "mean_R": float(R.mean())}


def sample_pairs(P, rows, rng, per_post=4, max_k=NB):
    kf = np.clip(np.ceil(P.flag_h[rows] * 4).astype(int), 1, max_k - 1)
    rr = np.repeat(rows, per_post); lo = np.repeat(kf, per_post)
    k = lo + (rng.random(len(rr)) * (max_k - lo)).astype(int)
    return rr, k


def fit_models(P, cum, logfol, H1, rng, with_xfit=True):
    """Forecast models on H1 (untreated) and the three correction functions mu(rows, k) on the level scale."""
    Xtr, Ntr, Vtr, Rtr = training_rows(P, H1, rng)
    mR = learner(1).fit(Xtr, np.log1p(Rtr)); mV = learner(1).fit(Xtr, np.log1p(Vtr))
    mVp = HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=50, random_state=1).fit(Xtr, Vtr)
    sm = lambda m, X, y: float(np.mean(np.exp(np.log1p(y) - m.predict(X))))  # Duan smearing, on the training rows
    smear = sm(mR, Xtr[:40000], Rtr[:40000])
    def mu_gbm(rows_, k):
        X, _, _, _ = P.at(rows_, np.full(len(rows_), k))
        return np.expm1(mR.predict(X)) * smear
    # linear correction on the seven matching features and log age
    rr, kk = sample_pairs(P, H1, rng)
    Xl = np.column_stack([match_features(cum, rr, kk, logfol), np.log(kk / 4.0)])
    Rl = (cum[rr, NB] - cum[rr, kk]).astype(float)
    lin = Ridge(alpha=1.0).fit(Xl, np.log1p(Rl))
    smear_lin = float(np.mean(np.exp(np.log1p(Rl) - lin.predict(Xl))))
    def mu_lin(rows_, k):
        kk_ = np.full(len(rows_), k)
        return np.expm1(lin.predict(np.column_stack([match_features(cum, rows_, kk_, logfol), np.log(kk_ / 4.0)]))) * smear_lin
    out = {"mods": (mR, mV, mVp), "mu": {"gbm": mu_gbm, "linear": mu_lin}}
    if with_xfit:
        ha = rng.random(len(H1)) < 0.5
        Xa, _, Va, Ra = training_rows(P, H1[ha], rng); Xb, _, _, Rb = training_rows(P, H1[~ha], rng)
        mRa = learner(1).fit(Xa, np.log1p(Ra)); mVa = learner(1).fit(Xa, np.log1p(Va))
        mVpa = HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=50, random_state=1).fit(Xa, Va)
        mRb = learner(2).fit(Xb, np.log1p(Rb)); smear_b = sm(mRb, Xb[:40000], Rb[:40000])
        def mu_xfit(rows_, k):
            X, _, _, _ = P.at(rows_, np.full(len(rows_), k))
            return np.expm1(mRb.predict(X)) * smear_b
        out["mods_a"] = (mRa, mVa, mVpa); out["mu"]["gbm_xfit"] = mu_xfit
    # one-hour-ahead increment forecast for the in-time placebo
    rr, kk = sample_pairs(P, H1, rng, max_k=NB - 4)
    Xw, _, _, _ = P.at(rr, kk)
    Ww = (cum[rr, kk + 4] - cum[rr, kk]).astype(float)
    mW = learner(3).fit(Xw, np.log1p(Ww)); smear_w = float(np.mean(np.exp(np.log1p(Ww[:40000]) - mW.predict(Xw[:40000]))))
    def mu_w(rows_, k):
        X, _, _, _ = P.at(rows_, np.full(len(rows_), k))
        return np.expm1(mW.predict(X)) * smear_w
    out["mu_w"] = mu_w
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(CFG["seed"])
    P = Panel()
    z = np.load(os.path.join(PROC, "x_panel.npz"))
    P.flag_h = z["flag_h"]
    fol = z["followers"].astype(float); logfol = np.log1p(fol)
    cum = P.cum0
    V = cum[:, NB].astype(float)
    U = np.where((P.group == "untreated") & (P.flag_h < 36))[0]
    flag_bin = np.where(np.isfinite(P.flag_h), np.ceil(P.flag_h * 4), 10 ** 6).astype(int)
    # models on a random half of the untreated posts; the other half supplies donors for the corrected
    # estimators and the placebo posts
    half = rng.random(len(U)) < 0.5
    H1, H2 = U[half], U[~half]
    F = fit_models(P, cum, logfol, H1, rng)
    print("models", round(time.time() - t0), flush=True)
    T_all = np.where(P.group == "treated")[0]
    kT_all = np.floor(P.delay_h[T_all] * 4).astype(int)
    ok = (kT_all >= K_MIN) & (kT_all <= K_MAX) & (flag_bin[T_all] <= kT_all)
    T, kT = T_all[ok], kT_all[ok]
    if SMOKE:
        pick = rng.choice(len(T), 3000, replace=False); T, kT = T[pick], kT[pick]
    n_boot = 100 if SMOKE else N_BOOT
    # placebo posts: untreated posts from H2 with pseudo-display bins drawn from the real display bins of
    # noted posts in the same ventile of first-hour reposts
    f1 = cum[:, 4].astype(float)
    cuts = np.unique(np.quantile(f1[np.concatenate([U, T])], np.arange(1, 20) / 20))
    vT, vP = np.searchsorted(cuts, f1[T], side="right"), np.searchsorted(cuts, f1[H2], side="right")
    pl_rows, pl_k = [], []
    for v in np.unique(vP):
        cand = H2[vP == v]; pool = kT[vT == v]
        if len(pool) == 0:
            continue
        for r in cand:
            for _ in range(5):
                kk = int(rng.choice(pool))
                if flag_bin[r] <= kk:
                    pl_rows.append(r); pl_k.append(kk); break
    pl_rows, pl_k = np.array(pl_rows), np.array(pl_k)
    sub = rng.choice(len(pl_rows), min(len(T), len(pl_rows)), replace=False)
    PL, kPL = pl_rows[sub], pl_k[sub]
    out = {"identification": __doc__, "K": K, "display_bins": [K_MIN, K_MAX], "display_bin_rule": "floor(delay*4): the partial bin before display is counted in R",
           "n_noted_in_panel": int(len(T_all)), "n_noted_used": int(len(T)), "n_placebo": int(len(PL)), "n_H1": int(len(H1)), "n_H2": int(len(H2)),
           "median_display_hours": float(np.median(kT) / 4), "median_flag_to_display_hours": float(np.median(P.delay_h[T] - P.flag_h[T]))}
    # ---- matching (two donor pools) and estimators ----
    blocks = {}
    for tag, rows, kk, excl in [("noted", T, kT, False), ("placebo", PL, kPL, True)]:
        MU, distU = match(cum, logfol, flag_bin, U, rows, kk, excl)
        MH, distH = match(cum, logfol, flag_bin, H2, rows, kk, excl)
        out[f"match_distance_{tag}_median"] = float(np.nanmedian(distU)); out[f"match_distance_{tag}_H2_median"] = float(np.nanmedian(distH))
        Robs = V[rows] - cum[rows, kk]
        R0p, _, _ = estimates(cum, V, MU, rows, kk, "plain")
        R0s, _, _ = estimates(cum, V, MU, rows, kk, "scaled")
        R0pH, zT, zD = estimates(cum, V, MH, rows, kk, "plain")
        sc = scores_at(P, F["mods"], rows, kk, fol)[0]; sc_a = scores_at(P, F["mods_a"], rows, kk, fol)[0]
        RdH = (V[MH] - cum[MH, kk[:, None]]).astype(float)
        blocks[f"{tag}_plain"] = (R0p, Robs, sc, None, MU, (V[MU] - cum[MU, kk[:, None]]).astype(float), zT, zD)
        blocks[f"{tag}_scaled"] = (R0s, Robs, sc, None, None, None, None, None)
        blocks[f"{tag}_plain_H2"] = (R0pH, Robs, sc, None, MH, RdH, zT, zD)
        for mname, mu_fn in F["mu"].items():
            R0b, muT, muD = estimates(cum, V, MH, rows, kk, "bc", mu_fn)
            key = {"gbm": f"{tag}_biascorr", "gbm_xfit": f"{tag}_biascorr_xfit", "linear": f"{tag}_biascorr_linear"}[mname]
            blocks[key] = (R0b, Robs, sc_a if mname == "gbm_xfit" else sc, mname, MH, RdH, muT, muD)
        print(tag, len(rows), round(time.time() - t0), flush=True)
    for nm, (R0, Ro, sc_, mname, M, Rd, muT, muD) in blocks.items():
        res = analyse(R0 - Ro, R0, sc_, np.random.default_rng(CFG["seed"] + 11), n_boot)
        if M is not None:
            res["otsu_rai"] = unit_bootstrap_terms(res, Ro, muT, Rd - muD, M, np.random.default_rng(CFG["seed"] + 13), n_boot)
        if nm.startswith("noted"):
            res["sensitivity"] = sensitivity(R0 - Ro, R0, res, blocks["noted_plain"][0])
            res["robustness"] = robustness(R0 - Ro, R0, res)
            res["estimands"] = estimands(R0 - Ro, R0)
        for k_ in ["top_indicators", "strat_weights", "dec_pred_remaining"]:
            res.pop(k_)
        out[nm] = res
        print(nm, round(res["rho_hat"], 3), [round(x, 3) for x in res["rho_hat_ci"]], "OR", [round(x, 3) for x in res.get("otsu_rai", {}).get("rho_hat", {}).get("ci", [])],
              "slope5", round(res["trend"]["top5"]["slope_pp_per_decile"], 2), "p", round(res["trend"]["top5"]["p_two_sided"], 3), round(time.time() - t0), flush=True)
    # ---- in-time placebos: windows [k-4, k] (matched at k-4) and [k-8, k-4] (matched at k-8) ----
    out["intime"] = {}
    scT_a = blocks["noted_biascorr_xfit"][2]["pred_remaining"]; scP_a = blocks["placebo_biascorr_xfit"][2]["pred_remaining"]
    for tag, rows, kk, excl, s_ in [("noted", T, kT, False, scT_a), ("placebo", PL, kPL, True, scP_a)]:
        _, decs = deciles_of(s_, len(rows), np.zeros(len(rows)))
        for back in (4, 8):
            obsU, plU, _, _, _, _ = pretrend(cum, logfol, flag_bin, U, rows, kk, excl, back)
            obs, pl, bc, M, muT, muD = pretrend(cum, logfol, flag_bin, H2, rows, kk, excl, back, F["mu_w"])
            rb = np.random.default_rng(CFG["seed"] + 17)
            boots = rb.integers(0, len(rows), (n_boot, len(rows)))
            def rel(o, c):
                pt = o.sum() / c.sum() - 1; b = o[boots].sum(1) / c[boots].sum(1) - 1
                return {"rel": float(pt), "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
            d = {"plain_U": rel(obsU, plU), "plain_H2": rel(obs, pl), "biascorr": rel(obs, bc),
                 "biascorr_by_decile": [float(obs[decs == q].sum() / bc[decs == q].sum() - 1) for q in range(7)],
                 "plain_by_decile": [float(obsU[decs == q].sum() / plU[decs == q].sum() - 1) for q in range(7)],
                 "mean_obs": float(obs.mean()), "mean_cf_bc": float(bc.mean())}
            # unit bootstrap for the corrected version (ratio of sums over units)
            res_tmp = {"dec_pred_remaining": decs, "top_indicators": {f"{r}@0.1": np.zeros(len(rows)) for r in RULES}, "strat_weights": {}}
            inc = (cum[M, (kk - back + 4)[:, None]] - cum[M, (kk - back)[:, None]]).astype(float)
            orb = unit_bootstrap_terms(res_tmp, obs, muT, inc - muD, M, np.random.default_rng(CFG["seed"] + 19), n_boot)
            d["biascorr_unit_ci"] = [-x for x in orb["rho_hat"]["ci"][::-1]]  # rho = (cf - obs)/cf -> rel = -rho/(1-rho) approx; store exact below
            d["biascorr_unit_rel_ci"] = [float(-c_ / (1 - c_)) for c_ in orb["rho_hat"]["ci"][::-1]]
            out["intime"][f"{tag}_back{back}"] = d
            print("intime", tag, back, {k_: (round(v["rel"], 4) if isinstance(v, dict) and "rel" in v else None) for k_, v in d.items() if isinstance(v, dict)}, round(time.time() - t0), flush=True)
    out["pretrend_ratio_noted"] = 1 + out["intime"]["noted_back4"]["plain_U"]["rel"]
    out["pretrend_ratio_placebo"] = 1 + out["intime"]["placebo_back4"]["plain_U"]["rel"]
    # ---- estimands on all noted posts displayed inside the panel (for comparison with published estimates) ----
    inside = (kT_all >= 1) & (kT_all <= NB - 1) & (flag_bin[T_all] <= kT_all)
    Ti, ki = T_all[inside], kT_all[inside]
    if SMOKE:
        pick = rng.choice(len(Ti), 3000, replace=False); Ti, ki = Ti[pick], ki[pick]
    MUi, _ = match(cum, logfol, flag_bin, U, Ti, ki, False); MHi, _ = match(cum, logfol, flag_bin, H2, Ti, ki, False)
    Roi = V[Ti] - cum[Ti, ki]
    R0pi, _, _ = estimates(cum, V, MUi, Ti, ki, "plain")
    R0bi, _, _ = estimates(cum, V, MHi, Ti, ki, "bc", F["mu"][PATH_MU])
    out["estimands_all_inside"] = {"n": int(len(Ti)), "display_bins": [1, NB - 1], "plain": estimands(R0pi - Roi, R0pi), f"biascorr_{PATH_MU}": estimands(R0bi - Roi, R0bi),
                                   "share_displayed_before_2h": float((ki < K_MIN).mean()), "share_displayed_after_33h": float((ki > K_MAX).mean())}
    print("estimands all inside", out["estimands_all_inside"]["plain"]["ratio_of_sums"], out["estimands_all_inside"][f"biascorr_{PATH_MU}"]["ratio_of_sums"], round(time.time() - t0), flush=True)
    json.dump(out, open(os.path.join(RES, "x_effects.json" if not SMOKE else "x_effects_smoke.json"), "w"), indent=1)
    if SMOKE or os.environ.get("SKIP_PATHS"):
        print("done", round(time.time() - t0), flush=True); return
    # ---- counterfactual (no-note) trajectories of every noted post displayed inside the panel, for the queue ----
    cf_plain, _, _ = counterfactual_paths(cum, MUi, Ti, ki)
    cf_bc, n_neg, n_cap = counterfactual_paths(cum, MHi, Ti, ki, R0=R0bi)
    cf_single, _, _ = counterfactual_paths(cum, MHi, Ti, ki, single_rng=np.random.default_rng(CFG["seed"] + 23))
    np.savez_compressed(os.path.join(PROC, "x_noted_cf.npz"), rows=Ti, k_display=ki, cf_cum=cf_bc.astype(np.float32),
                        cf_cum_plain=cf_plain.astype(np.float32), cf_cum_single=cf_single.astype(np.float32), path_mu=PATH_MU)
    out["paths"] = {"mu": PATH_MU, "n": int(len(Ti)), "n_negative_R0_set_to_zero": n_neg, "n_rescale_capped_at_10": n_cap,
                    "total_R0_plain": float((cf_plain[:, NB] - cum[Ti, ki]).sum()), "total_R0_bc": float((cf_bc[:, NB] - cum[Ti, ki]).sum()),
                    "total_R0_single": float((cf_single[:, NB] - cum[Ti, ki]).sum())}
    json.dump(out, open(os.path.join(RES, "x_effects.json"), "w"), indent=1)
    print("paths", out["paths"], round(time.time() - t0), flush=True)
    # ---- split-sample replication: refit forecasts, rebuild donor pool and matches ----
    splits = []
    for s in range(N_SPLITS):
        rs = np.random.default_rng(CFG["seed"] + 100 + s)
        half = rs.random(len(U)) < 0.5
        H1s, H2s = U[half], U[~half]
        Fs = fit_models(P, cum, logfol, H1s, rs)
        MUs, _ = match(cum, logfol, flag_bin, U, T, kT, False); MHs, _ = match(cum, logfol, flag_bin, H2s, T, kT, False)
        Robs = V[T] - cum[T, kT]
        rec = {"split_seed": int(CFG["seed"] + 100 + s)}
        sc = scores_at(P, Fs["mods"], T, kT, fol)[0]; sc_a = scores_at(P, Fs["mods_a"], T, kT, fol)[0]
        for est in ["plain", "gbm", "gbm_xfit", "linear"]:
            if est == "plain":
                R0, _, _ = estimates(cum, V, MUs, T, kT, "plain"); s_ = sc
            else:
                R0, _, _ = estimates(cum, V, MHs, T, kT, "bc", Fs["mu"][est]); s_ = sc_a if est == "gbm_xfit" else sc
            r = analyse(R0 - Robs, R0, s_, np.random.default_rng(CFG["seed"] + 11), 50)
            rec[est] = {"rho_hat": r["rho_hat"], "deciles_rho": [d["rho"] for d in r["deciles"]["pred_remaining"][:7]],
                        "slope5": r["trend"]["top5"]["slope_pp_per_decile"], "slope7": r["trend"]["top7"]["slope_pp_per_decile"],
                        "capture10": {k_: r["capture"][f"{k_}@0.1"]["averted_per_post"] for k_ in RULES},
                        "strat": {k_: v["mean"] for k_, v in r["strat"].items()}}
        splits.append(rec)
        print("split", s, {e: round(rec[e]["rho_hat"], 3) for e in ["plain", "gbm", "gbm_xfit", "linear"]}, round(time.time() - t0), flush=True)
        json.dump({"n_splits": len(splits), "splits": splits}, open(os.path.join(RES, "x_effects_splits.json"), "w"), indent=1)
    print("done", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
