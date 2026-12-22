"""Temporal validation on X: expanding-window splits by post creation time instead of shuffled cross-fitting.
Posts are cut into creation-time quintiles; for blocks 2-5 the models are trained on all earlier blocks only and
evaluated on that block. Same learners, inputs and decision-age draws as the main design.
Usage: python x_temporal.py [--draws D]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
import argparse
import numpy as np
from common import ART, learner, oracle_value, save, Timer, BUDGETS
from x_rev import panel, draw_tau
from x_experiment import to_bin


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--draws", type=int, default=3); ap.add_argument("--seed", type=int, default=20261117); a = ap.parse_args()
    T = Timer(); P = panel(); n = len(P.U)
    created = np.load(ART / "data" / "processed" / "x_panel.npz")["created_s"][P.U]
    block = np.searchsorted(np.quantile(created, [.2, .4, .6, .8]), created, side="right")
    assert set(np.unique(block)) == set(range(5))
    reps = []
    for d in range(a.draws):
        rng = np.random.default_rng([a.seed, d]); k = to_bin(draw_tau(P, rng, np.arange(n))); X, N, vel, R = P.at(P.U, k); V = N + R
        two = np.array([1, 3])
        for b in range(1, 5):
            tr, te = block < b, block == b
            fit = lambda y, cols=slice(None): learner(a.seed + d).fit(X[tr][:, cols], np.log1p(y[tr])).predict(X[te][:, cols])
            s = {"R": fit(R), "V": fit(V), "R2": fit(R, two)}
            s["conv"] = np.expm1(s["V"]) - N[te]; s["velocity"] = vel[te]
            tie = rng.permutation(te.sum())
            reps.append({str(q): {r: oracle_value(v, R[te], q, tie) for r, v in s.items()} for q in BUDGETS})
            print(d, b, round(100 * reps[-1]["0.1"]["R"], 2), round(100 * reps[-1]["0.1"]["V"], 2), T(), flush=True)
    vals = {q: {r: float(np.mean([x[q][r] for x in reps])) for r in reps[0][q]} for q in reps[0]}
    gaps = {q: {"target_gap": [float(x[q]["R"] - x[q]["V"]) for x in reps], "feature_gap": [float(x[q]["R"] - x[q]["R2"]) for x in reps]} for q in reps[0]}
    save("x_temporal.json", {"seed": a.seed, "draws": a.draws, "design": "expanding window over creation-time quintiles; train on earlier blocks, test on blocks 2-5",
                             "values": vals, "per_split_gaps": gaps, "seconds": T()})
    print({r: round(100 * v, 2) for r, v in vals["0.1"].items()})


if __name__ == "__main__":
    main()
