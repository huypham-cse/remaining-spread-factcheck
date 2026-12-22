"""Twitter/Weibo revision analyses.

refit : cascade bootstrap that REFITS all models in every replicate (Task 2.1) and also scores
        alternative value measures on the same replicates (Task 2.3).
clocks: decision-age / clock sensitivity C0..C4 (Task 2.2).

Usage: python cascade_rev.py {refit|clocks} [--n-boot B] [--seed S] [--jobs J]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse, json
import numpy as np
from joblib import Parallel, delayed
from common import ART, learner, oracle_value, precision_at_k, pct, save, Timer, BUDGETS
from core import Cascades, CFG

DESC = json.loads((ART / "results/descriptives.json").read_text())
DELAYS = np.load(ART / "results/cn_delays.npz")["delay_min"]
DELAYS = DELAYS[DELAYS < 36 * 60]
FULL, TWO = np.arange(10), np.array([1, 3])


def feats(C, idx, tau, win):
    """core.Cascades.features for an arbitrary (possibly repeated) index list; plus gains."""
    rows = []
    for i, T in zip(idx, tau):
        ts = C.times(i); k = np.searchsorted(ts, T, side="right"); past = ts[:k]
        c = lambda a, b: float(np.searchsorted(past, b, side="right") - np.searchsorted(past, a, side="right"))
        last = T - past[-1] if k else T
        rows.append([k, T, c(T - 10, T), c(T - win, T), c(T - 360, T), c(-1, 10), c(-1, 60),
                     last, (np.median(past) / T if k and T > 0 else 0.0), c(-1, T / 2) / max(k, 1)])
    X = np.array(rows, float); N, vel = X[:, 0].copy(), X[:, 3].copy()
    X[:, :8] = np.log1p(X[:, :8])
    return X, N, vel


def gains(C, idx, tau, scale):
    """Remaining spread plus alternative value measures, all on the source's clock."""
    out = {"remaining": [], "disc6": [], "disc12": [], "short6": []}
    for i, T in zip(idx, tau):
        ts = C.times(i); fut = ts[ts > T] - T
        out["remaining"].append(len(fut))
        out["disc6"].append(np.sum(0.5 ** (fut / (360 * scale))))
        out["disc12"].append(np.sum(0.5 ** (fut / (720 * scale))))
        out["short6"].append(np.sum(fut <= 360 * scale))
    return {k: np.asarray(v, float) for k, v in out.items()}


def t50(C):
    return np.array([C.times(i)[max(0, int(np.ceil(0.5 * len(C.times(i)))) - 1)] if len(C.times(i)) else 0.0 for i in range(C.n)])


def score_set(C, idx, groups, tau, win, seed, V):
    """Cross-fitted scores with folds assigned by original cascade id (no leakage of duplicates)."""
    X, N, vel = feats(C, idx, tau, win); R = V[idx] - N
    fold = np.random.default_rng(seed).permutation(5)[np.random.default_rng(seed + 1).integers(0, 5, C.n)][groups]
    s = {k: np.empty(len(idx)) for k in ("R", "V", "R2")}
    for f in range(5):
        tr, te = fold != f, fold == f
        s["R"][te] = learner(seed).fit(X[tr], np.log1p(R[tr])).predict(X[te])
        s["V"][te] = learner(seed).fit(X[tr], np.log1p(V[idx][tr])).predict(X[te])
        s["R2"][te] = learner(seed).fit(X[tr][:, TWO], np.log1p(R[tr])).predict(X[te][:, TWO])
    s["conv"] = np.expm1(s["V"]) - N
    s.update(velocity=vel, size=N, known_final=V[idx])
    return s, N


def evaluate(s, g, tie, budgets=BUDGETS):
    out = {}
    for q in budgets:
        J = {r: oracle_value(v, g, q, tie) for r, v in s.items()}
        J.update(target_gap=J["R"] - J["V"], feature_gap=J["R"] - J["R2"], contrast=J["R2"] - J["V"],
                 conversion=J["conv"] - J["V"], residual=J["R"] - J["conv"])
        out[str(q)] = J
    return out


def setup(name, clock):
    base = Cascades(name)
    sc = {"C0": DESC[name]["false"]["matched_scale"], "C1": DESC[name]["all"]["matched_scale"], "C2": 1.0}[clock if clock in ("C1", "C2") else "C0"]
    C = base.truncated(36 * 60 * sc)
    return C, sc


def refit_rep(name, b, seed):
    C, sc = setup(name, "C0"); win = 60 * sc
    rng = np.random.default_rng([seed, b, 7 if name == "twitter" else 11])
    idx = rng.integers(0, C.n, C.n) if b > 0 else np.arange(C.n)  # b=0 is the unresampled point estimate
    tau = rng.choice(DELAYS, C.n) * sc
    s, N = score_set(C, idx, idx, tau, win, seed + b, C.V)
    G = gains(C, idx, tau, sc)
    false = C.labels[idx] == CFG["primary_label"]
    tie = rng.permutation(len(idx))
    sf = {k: v[false] for k, v in s.items()}
    out = {"n_false": int(false.sum())}
    for gname, g in G.items():
        out[gname] = evaluate(sf, g[false], tie[false])
    # precision@K on remaining spread
    out["prec"] = {str(q): {r: precision_at_k(v, G["remaining"][false], q, tie[false]) for r, v in sf.items()} for q in BUDGETS}
    return out


def clock_rep(name, clock, d, seed):
    C, sc = setup(name, clock); H = 36 * 60 * sc; win = 60 * sc
    rng = np.random.default_rng([seed, d, 13 if name == "twitter" else 17, sum(map(ord, clock))])
    if clock in ("C0", "C1", "C2"):
        tau = rng.choice(DELAYS, C.n) * sc
    elif clock.startswith("C3"):
        tau = float(clock.split("_")[1]) * t50(C)
    else:  # C4: uniform on [0, H/2]
        tau = rng.random(C.n) * H / 2
    idx = np.arange(C.n)
    s, N = score_set(C, idx, idx, tau, win, seed + d, C.V)
    R = C.V - N; tie = rng.permutation(C.n)
    res = {}
    for sub, m in (("false", C.labels == CFG["primary_label"]), ("all", np.ones(C.n, bool))):
        res[sub] = evaluate({k: v[m] for k, v in s.items()}, R[m], tie[m])
    return res


def agg(reps, path):
    """Mean of b=0..B and percentile ranges of the resampled replicates (b>=1)."""
    def get(r):
        for p in path: r = r[p]
        return r
    v = np.array([get(r) for r in reps], float)
    return {"point": float(v[0]), "mean": float(np.nanmean(v[1:])) if len(v) > 1 else float(v[0]),
            "ci95": pct(v[1:]) if len(v) > 1 else None, "share_pos": float(np.mean(v[1:] > 0)) if len(v) > 1 else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["refit", "clocks"])
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--n-draws", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args(); T = Timer()
    if a.what == "refit":
        out = {"seed": a.seed, "n_boot": a.n_boot, "design": "cascade bootstrap (all cascades resampled, models refit with id-grouped 5-fold cross-fitting, one CN decision-age draw per replicate); evaluated on false cascades, matched clock", "sources": {}}
        for name in ("twitter", "weibo"):
            reps = Parallel(n_jobs=a.jobs)(delayed(refit_rep)(name, b, a.seed) for b in range(a.n_boot + 1))
            src = {"n_false": reps[0]["n_false"], "measures": {}, "precision_at_k": {}}
            for g in ("remaining", "disc6", "disc12", "short6"):
                src["measures"][g] = {q: {k: agg(reps, [g, q, k]) for k in reps[0][g][q]} for q in reps[0][g]}
            src["precision_at_k"] = {q: {k: agg(reps, ["prec", q, k]) for k in reps[0]["prec"][q]} for q in reps[0]["prec"]}
            out["sources"][name] = src
            print(name, "done", T(), flush=True)
        out["seconds"] = T(); save("cascade_refit.json", out)
    else:
        clocks = ["C0", "C1", "C2", "C3_0.25", "C3_0.5", "C3_1.0", "C4"]
        out = {"seed": a.seed, "n_draws": a.n_draws, "clocks": {
            "C0": "matched clock (false-cascade half-life), CN delays", "C1": "matched clock from ALL-cascade half-life, CN delays (label-free)",
            "C2": "raw 36 h clock, CN delays (label-free)", "C3_f": "decision age = f x own time-to-50%-of-size, matched clock (stress test: uses the future to place ages, not as a feature)",
            "C4": "decision age uniform on [0, H/2], matched clock (label-free ages)"}, "sources": {}}
        for name in ("twitter", "weibo"):
            out["sources"][name] = {}
            for ck in clocks:
                reps = Parallel(n_jobs=a.jobs)(delayed(clock_rep)(name, ck, d, a.seed) for d in range(a.n_draws))
                cell = {}
                for sub in ("false", "all"):
                    cell[sub] = {}
                    for q in reps[0][sub]:
                        cell[sub][q] = {}
                        for k in reps[0][sub][q]:
                            v = np.array([r[sub][q][k] for r in reps])
                            cell[sub][q][k] = {"mean": float(v.mean()), "range": pct(v), "share_pos": float((v > 0).mean())}
                        tg = np.array([r[sub][q]["target_gap"] for r in reps]); fg = np.array([r[sub][q]["feature_gap"] for r in reps])
                        cell[sub][q]["share_target_gt_feature"] = float((tg > fg).mean())
                out["sources"][name][ck] = cell
                print(name, ck, T(), flush=True)
        out["seconds"] = T(); save("cascade_clocks.json", out)


if __name__ == "__main__":
    main()
