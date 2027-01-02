"""X Community Notes benchmark (never-displayed posts) revision analyses.

refit : post bootstrap with all models refit per replicate (Task 2.1) + alternative value measures (Task 2.3)
strong: stronger learners and full-history inputs vs the two-input model (Task 2.5a)

Usage: python x_rev.py {refit|strong} [--n-boot B] [--seed S] [--jobs J]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse
import numpy as np
from joblib import Parallel, delayed
from common import learner, oracle_value, precision_at_k, pct, save, Timer, BUDGETS
from x_experiment import Panel, NB, to_bin

_P = None


def panel():
    global _P
    if _P is None:
        P = Panel()
        U = np.where(P.group == "untreated")[0]
        T = np.where((P.group == "treated") & (P.delay_h < NB / 4))[0]
        f1 = P.cum0[:, 4].astype(float)
        cuts = np.unique(np.quantile(f1[np.concatenate([U, T])], np.arange(1, 20) / 20))
        vU, vT = np.searchsorted(cuts, f1[U], side="right"), np.searchsorted(cuts, f1[T], side="right")
        P.U, P.vU = U, vU
        P.pools = [P.delay_h[T][vT == v] for v in range(len(cuts) + 1)]
        _P = P
    return _P


def draw_tau(P, rng, rows_local):
    tau = np.empty(len(rows_local)); v = P.vU[rows_local]
    for g in np.unique(v):
        m = v == g; tau[m] = rng.choice(P.pools[g], m.sum())
    return tau


def alt_gains(P, rows, k):
    """remaining, 6 h / 12 h half-life discounted remaining, and 6 h-horizon remaining (15-min bins)."""
    c = P.cum0[rows].astype(float); inc = np.diff(c, axis=1)  # n x 144; inc[:, j] is bin j+1
    j = np.arange(1, NB + 1)[None, :] - k[:, None]  # bins after decision
    fut = j > 0
    out = {"remaining": (inc * fut).sum(1)}
    for name, hl in (("disc6", 24), ("disc12", 48)):
        out[name] = (inc * fut * 0.5 ** (np.maximum(j, 0) / hl)).sum(1)
    out["short6"] = (inc * fut * (j <= 24)).sum(1)
    return out


def history_feats(P, rows, k):
    """Full-history inputs: last 16 bin counts individually + cumulative counts at 1,2,4,...,128 bins (capped at k)."""
    c = P.cum0[rows].astype(float); ar = np.arange(len(rows))
    g = lambda kk: c[ar, np.clip(kk, 0, NB)]
    last = [np.log1p(g(k - i) - g(k - i - 1)) for i in range(16)]
    cums = [np.log1p(g(np.minimum(k, b))) for b in (1, 2, 4, 8, 16, 32, 64, 128)]
    return np.column_stack(last + cums)


def crossfit(X, y, fold, seed, cols=None, **kw):
    out = np.empty(len(y)); Xc = X if cols is None else X[:, cols]
    for f in range(5):
        tr, te = fold != f, fold == f
        out[te] = learner(seed, **kw).fit(Xc[tr], np.log1p(y[tr])).predict(Xc[te])
    return out


def evaluate(s, g, tie):
    out = {}
    for q in BUDGETS:
        J = {r: oracle_value(v, g, q, tie) for r, v in s.items()}
        J.update(target_gap=J["R"] - J["V"], feature_gap=J["R"] - J["R2"], contrast=J["R2"] - J["V"],
                 conversion=J["conv"] - J["V"], residual=J["R"] - J["conv"])
        out[str(q)] = J
    return out


def refit_rep(b, seed):
    P = panel(); n = len(P.U); rng = np.random.default_rng([seed, b, 23])
    loc = rng.integers(0, n, n) if b > 0 else np.arange(n)
    rows = P.U[loc]; tau = draw_tau(P, rng, loc); k = to_bin(tau)
    X, N, vel, R = P.at(rows, k); V = N + R
    fold = np.random.default_rng([seed, b, 29]).integers(0, 5, n)[loc]  # fold by original post id
    s = {"R": crossfit(X, R, fold, seed + b), "V": crossfit(X, V, fold, seed + b), "R2": crossfit(X, R, fold, seed + b, [1, 3])}
    s["conv"] = np.expm1(s["V"]) - N
    s.update(velocity=vel, size=N, known_final=V)
    G = alt_gains(P, rows, k); assert np.allclose(G["remaining"], R)
    tie = rng.permutation(n)
    out = {g: evaluate(s, G[g], tie) for g in G}
    out["prec"] = {str(q): {r: precision_at_k(v, R, q, tie) for r, v in s.items()} for q in BUDGETS}
    return out


def strong_rep(d, seed):
    P = panel(); n = len(P.U); rng = np.random.default_rng([seed, d, 31])
    rows = P.U; tau = draw_tau(P, rng, np.arange(n)); k = to_bin(tau)
    X, N, vel, R = P.at(rows, k); Xh = np.column_stack([X, history_feats(P, rows, k)])
    fold = np.random.default_rng([seed, d, 37]).integers(0, 5, n)
    big = dict(max_iter=1000, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=20, early_stopping=True, validation_fraction=0.1, n_iter_no_change=30)
    s = {"R": crossfit(X, R, fold, seed + d), "R2": crossfit(X, R, fold, seed + d, [1, 3]),
         "R_big": crossfit(X, R, fold, seed + d, **big), "R_hist": crossfit(Xh, R, fold, seed + d),
         "R_hist_big": crossfit(Xh, R, fold, seed + d, **big), "R2_big": crossfit(X, R, fold, seed + d, [1, 3], **big),
         "V_hist_big": crossfit(Xh, N + R, fold, seed + d, **big), "velocity": vel}
    tie = rng.permutation(n)
    return {str(q): {r: oracle_value(v, R, q, tie) for r, v in s.items()} for q in BUDGETS}


def agg(reps, path):
    def get(r):
        for p in path: r = r[p]
        return r
    v = np.array([get(r) for r in reps], float)
    return {"point": float(v[0]), "mean": float(np.nanmean(v[1:])), "ci95": pct(v[1:]), "share_pos": float(np.mean(v[1:] > 0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["refit", "strong"])
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--n-draws", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(); T = Timer()
    if a.what == "refit":
        reps = Parallel(n_jobs=a.jobs)(delayed(refit_rep)(b, a.seed) for b in range(a.n_boot + 1))
        out = {"seed": a.seed, "n_boot": a.n_boot, "n_posts": len(panel().U),
               "design": "post bootstrap of never-displayed X posts, all models refit with id-grouped 5-fold cross-fitting, one matched decision-age draw per replicate",
               "measures": {g: {q: {k: agg(reps, [g, q, k]) for k in reps[0][g][q]} for q in reps[0][g]} for g in ("remaining", "disc6", "disc12", "short6")},
               "precision_at_k": {q: {k: agg(reps, ["prec", q, k]) for k in reps[0]["prec"][q]} for q in reps[0]["prec"]},
               "seconds": T()}
        save("x_refit.json", out)
    else:
        reps = Parallel(n_jobs=a.jobs)(delayed(strong_rep)(d, a.seed) for d in range(a.n_draws))
        out = {"seed": a.seed, "n_draws": a.n_draws, "models": {
            "R": "GBT 200 iter, 11 inputs (paper)", "R2": "GBT 200 iter, age + last-hour reposts",
            "R_big": "GBT up to 1000 iter, 63 leaves, early stopping, 11 inputs", "R_hist": "GBT 200 iter, 11 inputs + 24 full-history inputs",
            "R_hist_big": "large GBT on 35 inputs", "R2_big": "large GBT on 2 inputs", "V_hist_big": "large GBT terminal target on 35 inputs"},
            "values": {q: {r: {"mean": float(np.mean([x[q][r] for x in reps])), "range": pct([x[q][r] for x in reps])} for r in reps[0][q]} for q in reps[0]},
            "seconds": T()}
        save("x_strong.json", out)


if __name__ == "__main__":
    main()
