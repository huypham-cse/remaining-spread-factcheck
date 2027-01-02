"""Shared helpers for the v12 revision analyses (refit intervals, clocks, alternative value measures)."""
import json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
# artifact root: holds code/, results/ and (not redistributed) data/. In the released package it is the folder above submission/.
ART = HERE.parents[1]
if not (ART / "code" / "x_experiment.py").exists():
    ART = Path(os.environ.get("FACTCHECK_ARTIFACT_ROOT", HERE.parents[2] / "research-project/research-project/artifact"))
sys.path.insert(0, str(ART / "code"))
RES = HERE.parent / "results"
RES.mkdir(exist_ok=True)

from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

BUDGETS = (0.02, 0.05, 0.1, 0.2)


def learner(seed, **kw):
    p = dict(max_iter=200, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=50, random_state=seed)
    p.update(kw)
    return HistGradientBoostingRegressor(**p)


def oracle_value(score, gain, q, tie):
    """Oracle-normalized selection value: true gain of the top-K by score / best top-K gain.
    Ties broken by a fixed per-item rank (deterministic)."""
    n = len(gain); k = max(1, int(round(q * n)))
    best = np.sort(gain)[::-1][:k].sum()
    sel = np.lexsort((tie, -np.asarray(score, float)))[:k]
    return float(gain[sel].sum() / best) if best > 0 else float("nan")


def precision_at_k(score, gain, q, tie):
    """Share of the selected top-K that belongs to the true top-K by gain (magnitude-free)."""
    n = len(gain); k = max(1, int(round(q * n)))
    sel = np.lexsort((tie, -np.asarray(score, float)))[:k]
    true = np.lexsort((tie, -np.asarray(gain, float)))[:k]
    return float(len(np.intersect1d(sel, true)) / k)


def pct(x, lo=2.5, hi=97.5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return [float(np.percentile(x, lo)), float(np.percentile(x, hi))] if len(x) else [None, None]


def save(name, obj):
    p = RES / name
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    print("wrote", p, flush=True)


class Timer:
    def __init__(self): self.t = time.time()
    def __call__(self): return round(time.time() - self.t, 1)
