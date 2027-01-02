"""Shared routines: cascade container, decision-time features, prioritisation metrics."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROC = os.path.join(HERE, "..", "data", "processed")
RES = os.path.join(HERE, "..", "results")
CFG = json.load(open(os.path.join(HERE, "config.json")))


class Cascades:
    """Sorted event delays (minutes since the source post) for a set of cascades."""

    def __init__(self, name):
        z = np.load(os.path.join(PROC, name + ".npz"))
        self.name = name
        self.ids, self.labels = z["ids"], z["labels"]
        self.off, self.t = z["offsets"], z["times_min"]
        self.n = len(self.ids)
        self.V = np.diff(self.off).astype(float)

    def truncated(self, horizon_min):
        """Copy with every cascade cut at the given age (events after the horizon removed)."""
        C = object.__new__(Cascades)
        C.name, C.ids, C.labels, C.n = self.name, self.ids, self.labels, self.n
        keep = [self.times(i)[self.times(i) <= horizon_min] for i in range(self.n)]
        lens = np.array([len(x) for x in keep])
        C.off = np.concatenate([[0], np.cumsum(lens)]); C.t = np.concatenate(keep)
        C.V = lens.astype(float)
        return C

    def times(self, i):
        return self.t[self.off[i]:self.off[i + 1]]

    def count_before(self, tau):
        """N_i(tau_i): number of events with delay <= tau_i (vectorised over cascades)."""
        tau = np.broadcast_to(np.asarray(tau, float), (self.n,))
        return np.array([np.searchsorted(self.times(i), tau[i], side="right") for i in range(self.n)], float)

    def features(self, tau, vel_win):
        """Features observable at age tau_i. Returns (X, names, N, velocity)."""
        tau = np.broadcast_to(np.asarray(tau, float), (self.n,))
        rows = []
        for i in range(self.n):
            ts, T = self.times(i), tau[i]
            k = np.searchsorted(ts, T, side="right")
            past = ts[:k]
            c = lambda a, b: float(np.searchsorted(past, b, side="right") - np.searchsorted(past, a, side="right"))
            last = T - past[-1] if k else T
            rows.append([k, T, c(T - 10, T), c(T - vel_win, T), c(T - 360, T), c(-1, 10), c(-1, 60),
                         last, (np.median(past) / T if k and T > 0 else 0.0), c(-1, T / 2) / max(k, 1)])
        X = np.array(rows, float)
        N, vel = X[:, 0].copy(), X[:, 3].copy()
        for j in [0, 1, 2, 3, 4, 5, 6, 7]:
            X[:, j] = np.log1p(X[:, j])
        names = ["logN", "logAge", "logC10", "logC60", "logC360", "logFirst10", "logFirst60", "logSinceLast",
                 "medianFrac", "halfFrac"]
        return X, names, N, vel


def _order(score, rng):
    """Descending order with random tie-breaking."""
    return np.lexsort((rng.random(len(score)), -np.asarray(score, float)))


def capture(score, gain, q, rng):
    """Share of the oracle's gain obtained when the top-q fraction by `score` is treated."""
    k = max(1, int(round(q * len(gain))))
    best = np.sort(gain)[::-1][:k].sum()
    return gain[_order(score, rng)[:k]].sum() / best if best > 0 else np.nan


def autoc(score, gain, rng):
    """Area under the targeting operator characteristic (Yadlowsky et al.): mean over
    q of [mean gain in the top-q by score - overall mean gain]."""
    g = gain[_order(score, rng)]
    toc = np.cumsum(g) / np.arange(1, len(g) + 1) - g.mean()
    return toc.mean()


def qini(score, gain, rng):
    """Qini coefficient: area between the cumulative-gain curve and the random diagonal,
    as a share of total gain."""
    g = gain[_order(score, rng)]
    cum = np.cumsum(g) / max(g.sum(), 1e-12)
    return (cum - np.arange(1, len(g) + 1) / len(g)).mean()


def discordance(a, b):
    """Rank-inversion rates between scores a and b. Returns (rate among pairs strictly
    ordered by both, rate among all pairs with tied pairs counted as not inverted)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    iu = np.triu_indices(len(a), 1)
    p = (np.sign(a[:, None] - a[None, :]) * np.sign(b[:, None] - b[None, :]))[iu]
    strict = p != 0
    return (float((p[strict] < 0).mean()) if strict.any() else float("nan")), float((p < 0).mean())


def all_metrics(score, gain, budgets, rng, best=None):
    """capture@q, AUTOC and Qini from a single ordering (same definitions as above).
    `best` optionally carries the oracle's (sorted-gain cumulative sums, AUTOC)."""
    g = gain[_order(score, rng)]
    n = len(g)
    cs = np.cumsum(g)
    if best is None:
        bs = np.cumsum(np.sort(gain)[::-1])
        best = (bs, (bs / np.arange(1, n + 1) - gain.mean()).mean())
    out = {}
    for q in budgets:
        k = max(1, int(round(q * n)))
        out[f"capture@{q}"] = cs[k - 1] / best[0][k - 1] if best[0][k - 1] > 0 else np.nan
    out["autoc_ratio"] = (cs / np.arange(1, n + 1) - g.mean()).mean() / best[1]
    out["qini"] = (cs / max(cs[-1], 1e-12) - np.arange(1, n + 1) / n).mean()
    return out, best
