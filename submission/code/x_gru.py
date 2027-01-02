"""Task 2.5b: minimal deep sequence baseline on X. A 1-layer GRU reads the whole 15-minute repost sequence up to the
decision bin (causal: the output at bin k depends only on bins <= k) plus age, followers and verification, and predicts
log1p remaining reposts. Same decision ages and folds as the GBT models it is compared with.
Usage: python x_gru.py [--draws D] [--epochs E] [--seed S]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "16")
import argparse
import numpy as np
import torch
from torch import nn
from common import oracle_value, save, Timer, BUDGETS
from x_rev import panel, draw_tau, crossfit
from x_experiment import NB, to_bin


class GRU(nn.Module):
    def __init__(self, h=32):
        super().__init__()
        self.rnn = nn.GRU(1, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h + 3, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, seq, k, static):
        out, _ = self.rnn(seq.unsqueeze(-1))                      # (n, 144, h)
        hk = out[torch.arange(len(k)), k - 1]                     # state after the decision bin
        return self.head(torch.cat([hk, static], 1)).squeeze(1)


def fit_predict(seq, k, st, y, tr, te, seed, epochs):
    torch.manual_seed(seed); m = GRU(); opt = torch.optim.Adam(m.parameters(), 3e-3)
    S, K, ST, Y = (torch.as_tensor(a) for a in (seq, k, st, y))
    g = np.random.default_rng(seed)
    for _ in range(epochs):
        for b in np.array_split(g.permutation(tr), max(1, len(tr) // 1024)):
            opt.zero_grad(); loss = ((m(S[b], K[b], ST[b]) - Y[b]) ** 2).mean(); loss.backward(); opt.step()
    with torch.no_grad():
        return np.concatenate([m(S[b], K[b], ST[b]).numpy() for b in np.array_split(te, max(1, len(te) // 4096))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261111); a = ap.parse_args(); T = Timer()
    P = panel(); rows = P.U; n = len(rows)
    inc = np.diff(P.cum0[rows], axis=1).astype(np.float32); seq = np.log1p(inc)  # (n, 144) per-bin reposts
    reps = []
    for d in range(a.draws):
        rng = np.random.default_rng([a.seed, d, 31])  # same stream as x_rev.strong_rep -> same ages/folds
        k = to_bin(draw_tau(P, rng, np.arange(n))); fold = np.random.default_rng([a.seed, d, 37]).integers(0, 5, n)
        X, N, vel, R = P.at(rows, k)
        st = np.column_stack([np.log(k / 4.0), P.logfol[rows], P.verified[rows]]).astype(np.float32)
        y = np.log1p(R).astype(np.float32); g = np.empty(n)
        for f in range(5):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            g[te] = fit_predict(seq, k, st, y, tr, te, a.seed + d * 10 + f, a.epochs)
            print("draw", d, "fold", f, T(), flush=True)
        s = {"gru": g, "R": crossfit(X, R, fold, a.seed + d), "R2": crossfit(X, R, fold, a.seed + d, [1, 3]), "velocity": vel}
        tie = rng.permutation(n)
        reps.append({str(q): {r: oracle_value(v, R, q, tie) for r, v in s.items()} for q in BUDGETS})
    out = {"seed": a.seed, "draws": a.draws, "epochs": a.epochs, "model": "1-layer GRU (hidden 32) on log1p per-bin reposts up to the decision bin + [log age, log followers, verified] -> MLP; MSE on log1p remaining",
           "values": {q: {r: float(np.mean([x[q][r] for x in reps])) for r in reps[0][q]} for q in reps[0]}, "seconds": T()}
    save("x_gru.json", out)


if __name__ == "__main__":
    main()
