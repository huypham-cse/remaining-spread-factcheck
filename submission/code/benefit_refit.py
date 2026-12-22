"""Displayed-note evaluation with full refit intervals, a display-delay dose-response and a temporal hold-out.

refit   : each replicate resamples the never-displayed training posts (fresh decision ages), refits every ranking
          model, and resamples the displayed posts; reports all budgets, three display-delay groups and seven
          finer delay bins, plus averted reposts per checked post.
temporal: ranking models trained only on never-displayed posts created in the first half of the panel, evaluated
          on notes displayed on posts created in the second half.
Value of a post = estimated reposts averted by its displayed note (see benefit_rev.py).
Usage: python benefit_refit.py {refit|temporal} [--n-boot B] [--jobs J]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse
import numpy as np
from joblib import Parallel, delayed
from common import ART, learner, oracle_value, pct, save, Timer, BUDGETS
from x_rev import panel, draw_tau
from x_experiment import to_bin, NB

GROUPS = (("<6", 0, 6), ("6-12", 6, 12), (">=12", 12, 37))
FINE = ((0, 3), (3, 6), (6, 9), (9, 12), (12, 18), (18, 24), (24, 37))
RULES = ("rem", "fin", "two", "conv", "convpois", "last", "size")
_D = None


def displayed():
    global _D
    if _D is None:
        P = panel(); z = np.load(ART / "results/rerun-20261011/x_noted_cf_rerun.npz")
        rows, k = z["rows"], z["k_display"]; cf = z["cf_cum"].astype(float); ii = np.arange(len(rows))
        obs = P.cum0[rows].astype(float)
        ben = (cf[:, NB] - cf[ii, k]) - (obs[:, NB] - obs[ii, k])
        Xt, Nt, velt, _ = P.at(rows, k)
        _D = dict(rows=rows, k=k, ben=ben, Xt=Xt, Nt=Nt.astype(float), velt=velt.astype(float), age=k / 4.0,
                  spent=Nt / np.maximum(cf[:, NB], 1), cf_rem=cf[:, NB] - cf[ii, k])
    return _D


def scores(train_loc, rng, seed, D):
    """Fit the four ranking models on never-displayed posts train_loc (indices into P.U) and score displayed posts."""
    P = panel(); k = to_bin(draw_tau(P, rng, train_loc)); X, N, vel, R = P.at(P.U[train_loc], k); V = N + R
    two = np.array([1, 3]); Xt = D["Xt"]
    fit = lambda y, cols=slice(None), **kw: learner(seed, **kw).fit(X[:, cols], y)
    fin = np.expm1(fit(np.log1p(V)).predict(Xt))
    return {"rem": np.expm1(fit(np.log1p(R)).predict(Xt)), "fin": fin, "conv": fin - D["Nt"],  # conv: the same forecast minus observed reposts
            "two": np.expm1(fit(np.log1p(R), two).predict(Xt[:, two])),
            "convpois": fit(V, loss="poisson").predict(Xt) - D["Nt"], "last": D["velt"], "size": D["Nt"]}


def evaluate(S, D, idx, rng):
    """All budgets on posts idx, plus 10%-budget values inside delay groups and fine bins."""
    ben = D["ben"][idx]; age = D["age"][idx]; tie = rng.permutation(len(idx)); out = {}
    for q in BUDGETS:
        K = max(1, int(round(q * len(idx)))); c = {}
        for r in RULES:
            s = S[r][idx]; c[r] = oracle_value(s, ben, q, tie); c[r + "_per_post"] = float(ben[np.lexsort((tie, -s))[:K]].mean())
        out[str(q)] = c
    for name, bins in (("groups", [(lo, hi) for _, lo, hi in GROUPS]), ("fine", FINE), ("lt24", [(0, 24)])):
        out[name] = []
        for lo, hi in bins:
            m = (age >= lo) & (age < hi); t = rng.permutation(int(m.sum()))
            out[name].append({r: oracle_value(S[r][idx][m], ben[m], 0.1, t) for r in RULES})
    return out


def rep(b, seed):
    P = panel(); D = displayed(); n = len(P.U); m = len(D["ben"]); rng = np.random.default_rng([seed, b, 31])
    loc = rng.integers(0, n, n) if b > 0 else np.arange(n)
    idx = rng.integers(0, m, m) if b > 0 else np.arange(m)
    return evaluate(scores(loc, rng, seed + b, D), D, idx, rng)


def summarize(reps):
    g = lambda f: np.array([f(x) for x in reps[1:]]); S = {}
    for q in map(str, BUDGETS):
        S[q] = {"reuse_cost": pct(g(lambda x: x[q]["rem"] - x[q]["fin"])),
                "conversion_gain": pct(g(lambda x: x[q]["conv"] - x[q]["fin"])),
                "recovered_share": pct(g(lambda x: (x[q]["conv"] - x[q]["fin"]) / (x[q]["rem"] - x[q]["fin"]))),
                "feature_gap": pct(g(lambda x: x[q]["rem"] - x[q]["two"])),
                "rem_minus_last": pct(g(lambda x: x[q]["rem"] - x[q]["last"])),
                "relative_gain_averted": pct(g(lambda x: x[q]["rem_per_post"] / x[q]["fin_per_post"] - 1)),
                "recovered_share_quantiles": [float(v) for v in np.percentile(g(lambda x: (x[q]["conv"] - x[q]["fin"]) / (x[q]["rem"] - x[q]["fin"])), [10, 25, 50, 75, 90])],
                "recovered_share_poisson": pct(g(lambda x: (x[q]["convpois"] - x[q]["fin"]) / (x[q]["rem"] - x[q]["fin"]))),
                "recovered_share_poisson_below_half": float((g(lambda x: (x[q]["convpois"] - x[q]["fin"]) / (x[q]["rem"] - x[q]["fin"])) < 0.5).mean()),
                "recovered_share_min": float(g(lambda x: (x[q]["conv"] - x[q]["fin"]) / (x[q]["rem"] - x[q]["fin"])).min()),
                "share_cost_positive": float((g(lambda x: x[q]["rem"] - x[q]["fin"]) > 0).mean()),
                "point": {r: reps[0][q][r] for r in RULES},
                "point_relative_gain_averted": reps[0][q]["rem_per_post"] / reps[0][q]["fin_per_post"] - 1,
                "mean": {r: float(g(lambda x: x[q][r]).mean()) for r in RULES}}
    for name in ("groups", "fine", "lt24"):
        S[name] = [{"reuse_cost": pct(g(lambda x: x[name][i]["rem"] - x[name][i]["fin"])),
                    "feature_gap": pct(g(lambda x: x[name][i]["rem"] - x[name][i]["two"])),
                    "conv_minus_rem": pct(g(lambda x: x[name][i]["conv"] - x[name][i]["rem"])),
                    "conversion_gain": pct(g(lambda x: x[name][i]["conv"] - x[name][i]["fin"])),
                    "recovered_share": pct(g(lambda x: (x[name][i]["conv"] - x[name][i]["fin"]) / (x[name][i]["rem"] - x[name][i]["fin"]))),
                    "recovered_share_median": float(np.median(g(lambda x: (x[name][i]["conv"] - x[name][i]["fin"]) / (x[name][i]["rem"] - x[name][i]["fin"])))),
                    "point": reps[0][name][i], "mean": {r: float(g(lambda x: x[name][i][r]).mean()) for r in RULES}}
                   for i in range(len(reps[0][name]))]
    return S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["refit", "temporal"])
    ap.add_argument("--n-boot", type=int, default=200); ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--jobs", type=int, default=6); a = ap.parse_args()
    T = Timer(); P = panel(); D = displayed()
    if a.mode == "refit":
        reps = Parallel(n_jobs=a.jobs)(delayed(rep)(b, a.seed) for b in range(a.n_boot + 1))
        save("benefit_refit_raw.json", reps); S = summarize(reps); age = D["age"]; desc = []
        for lo, hi in FINE:
            m = (age >= lo) & (age < hi); rf = np.clip(D["cf_rem"][m] / np.maximum(D["cf_rem"][m] + D["Nt"][m], 1), 1e-4, 1)
            desc.append({"lo": lo, "hi": hi, "n": int(m.sum()), "median_spent_share": float(np.median(D["spent"][m])),
                         "sd_log_remaining_fraction": float(np.log(rf).std())})
        save("benefit_refit.json", {"seed": a.seed, "n_boot": a.n_boot, "summary": S, "groups": [g[0] for g in GROUPS],
                                    "fine_bins": desc, "seconds": T(),
                                    "design": "replicate = bootstrap of never-displayed training posts with fresh ages, all models refit, bootstrap of displayed posts; 2.5-97.5 percentiles"})
        print({q: (S[q]["reuse_cost"], S[q]["relative_gain_averted"], S[q]["share_cost_positive"]) for q in map(str, BUDGETS)})
        for d, s in zip(desc, S["fine"]): print(d, [round(100 * v, 1) for v in s["reuse_cost"]], round(100 * (s["point"]["rem"] - s["point"]["fin"]), 1))
    else:
        created = np.load(ART / "data" / "processed" / "x_panel.npz")["created_s"]
        cut = np.median(created[np.concatenate([P.U, D["rows"]])])
        tr = np.where(created[P.U] < cut)[0]; te = np.where(created[D["rows"]] >= cut)[0]
        assert len(tr) > 10000 and len(te) > 1000
        runs = []
        for d in range(5):
            rng = np.random.default_rng([a.seed, d, 37]); runs.append(evaluate(scores(tr, rng, a.seed + d, D), D, te, rng))
        avg = lambda f: float(np.mean([f(x) for x in runs]))
        out = {q: {r: avg(lambda x: x[q][r]) for r in RULES} for q in map(str, BUDGETS)}
        out["groups"] = [{r: avg(lambda x: x["groups"][i][r]) for r in RULES} for i in range(3)]
        save("benefit_temporal.json", {"seed": a.seed, "draws": 5, "n_train": int(len(tr)), "n_test": int(len(te)), "values": out, "seconds": T(),
                                       "design": "train on never-displayed posts created before the panel's median creation time; evaluate on notes displayed on posts created after it"})
        print(len(tr), len(te), {r: round(100 * v, 1) for r, v in out["0.1"].items()}, [{r: round(100 * v, 1) for r, v in g.items()} for g in out["groups"]])


if __name__ == "__main__":
    main()
