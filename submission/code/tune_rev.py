"""Target-specific hyperparameter tuning on X: does the target-vs-feature ordering survive when every model is tuned
for its own target? For each model (R, V, R2, V2) a grid is searched on an inner 80/20 split of fold-0 training rows,
selecting by validation MSE on its own log1p target; the selected setting is then cross-fitted on all five folds.
Usage: python tune_rev.py [--draws D]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "16")
import argparse, itertools
import numpy as np
from common import learner, oracle_value, save, Timer, BUDGETS
from x_rev import panel, draw_tau, crossfit
from x_experiment import to_bin

GRID = [dict(max_leaf_nodes=l, learning_rate=r, min_samples_leaf=m, max_iter=1000, early_stopping=True, validation_fraction=0.1, n_iter_no_change=30)
        for l, r, m in itertools.product((15, 31, 63, 127), (0.03, 0.08, 0.15), (20, 50, 200))]


def tune(X, y, fold, cols, seed):
    tr = np.where(fold != 0)[0]; rng = np.random.default_rng(seed); rng.shuffle(tr)
    cut = int(0.8 * len(tr)); a, b = tr[:cut], tr[cut:]; Xc = X[:, cols]
    best = min(GRID, key=lambda p: np.mean((learner(seed, **p).fit(Xc[a], np.log1p(y[a])).predict(Xc[b]) - np.log1p(y[b])) ** 2))
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--draws", type=int, default=2); ap.add_argument("--seed", type=int, default=20261115); a = ap.parse_args()
    T = Timer(); P = panel(); n = len(P.U); reps = []; chosen = []
    for d in range(a.draws):
        rng = np.random.default_rng([a.seed, d, 79]); k = to_bin(draw_tau(P, rng, np.arange(n))); X, N, vel, R = P.at(P.U, k); V = N + R
        fold = np.random.default_rng([a.seed, d, 83]).integers(0, 5, n); full, two = np.arange(X.shape[1]), np.array([1, 3])
        s, ch = {}, {}
        for nm, y, cols in (("R", R, full), ("V", V, full), ("R2", R, two), ("V2", V, two)):
            p = tune(X, y, fold, cols, a.seed + d); ch[nm] = {k_: v for k_, v in p.items() if k_ in ("max_leaf_nodes", "learning_rate", "min_samples_leaf")}
            s[nm] = crossfit(X, y, fold, a.seed + d, cols, **p); print(d, nm, ch[nm], T(), flush=True)
        s["conv"] = np.expm1(s["V"]) - N; s["velocity"] = vel
        tie = rng.permutation(n); reps.append({str(q): {r: oracle_value(v, R, q, tie) for r, v in s.items()} for q in BUDGETS}); chosen.append(ch)
    vals = {q: {r: float(np.mean([x[q][r] for x in reps])) for r in reps[0][q]} for q in reps[0]}
    save("x_tuned.json", {"seed": a.seed, "draws": a.draws, "grid_size": len(GRID), "selection": "inner 80/20 split of fold-0 training rows, validation MSE on own log1p target",
                          "chosen": chosen, "values": vals, "seconds": T()})
    print({r: round(100 * v, 2) for r, v in vals["0.1"].items()})


if __name__ == "__main__":
    main()
