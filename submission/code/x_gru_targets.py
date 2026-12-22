"""Target contrast inside a neural sequence model. The GRU of x_gru.py (whole 15-minute repost sequence up to the
review bin, plus age, followers and verification) is trained twice, on log remaining spread and on log final size.
bench    : cross-fitted on never-displayed X posts, value = remaining spread (same folds and ages as x_gru.py, draw 0).
displayed: trained on all never-displayed posts, scored on displayed notes at their display bins,
           value = estimated averted reposts (as in benefit_rev.py).
Usage: python x_gru_targets.py [--epochs E] [--seed S]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
import argparse
import numpy as np
import torch
from common import ART, oracle_value, save, Timer, BUDGETS
from x_rev import panel, draw_tau
from x_experiment import NB, to_bin
from x_gru import GRU

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def fit(seq, k, st, y, tr, seed, epochs):
    torch.manual_seed(seed); m = GRU().to(DEV); opt = torch.optim.Adam(m.parameters(), 3e-3)
    S, K, ST, Y = (torch.as_tensor(a).to(DEV) for a in (seq, k, st, y)); g = np.random.default_rng(seed)
    for _ in range(epochs):
        for b in np.array_split(g.permutation(tr), max(1, len(tr) // 1024)):
            b = torch.as_tensor(b).to(DEV); opt.zero_grad(); loss = ((m(S[b], K[b], ST[b]) - Y[b]) ** 2).mean(); loss.backward(); opt.step()
    return m


def predict(m, seq, k, st):
    S, K, ST = (torch.as_tensor(a).to(DEV) for a in (seq, k, st))
    with torch.no_grad():
        return np.concatenate([m(S[b], K[b], ST[b]).cpu().numpy() for b in torch.split(torch.arange(len(k)).to(DEV), 4096)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--seed", type=int, default=20261111)
    a = ap.parse_args(); T = Timer(); P = panel(); rows = P.U; n = len(rows)
    seq = np.log1p(np.diff(P.cum0[rows], axis=1).astype(np.float32))
    rng = np.random.default_rng([a.seed, 0, 31]); k = to_bin(draw_tau(P, rng, np.arange(n))); fold = np.random.default_rng([a.seed, 0, 37]).integers(0, 5, n)
    X, N, vel, R = P.at(rows, k); V = N + R
    st = np.column_stack([np.log(k / 4.0), P.logfol[rows], P.verified[rows]]).astype(np.float32)
    yR, yV = np.log1p(R).astype(np.float32), np.log1p(V).astype(np.float32)
    # bench: cross-fitted
    gR, gV = np.empty(n), np.empty(n)
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        gR[te] = predict(fit(seq, k, st, yR, tr, a.seed + f, a.epochs), seq[te], k[te], st[te])
        gV[te] = predict(fit(seq, k, st, yV, tr, a.seed + f, a.epochs), seq[te], k[te], st[te])
        print("fold", f, T(), flush=True)
    tie = rng.permutation(n); s = {"gru_remaining": gR, "gru_final": gV, "gru_final_minus_N": np.expm1(gV) - N, "velocity": vel}
    bench = {str(q): {r: oracle_value(v, R, q, tie) for r, v in s.items()} for q in BUDGETS}
    print("bench", {r: round(100 * v, 2) for r, v in bench["0.1"].items()}, flush=True)
    # displayed notes
    z = np.load(ART / "results/rerun-20261011/x_noted_cf_rerun.npz"); rt, kd = z["rows"], z["k_display"]; cf = z["cf_cum"].astype(float); ii = np.arange(len(rt))
    obs = P.cum0[rt].astype(float); ben = (cf[:, NB] - cf[ii, kd]) - (obs[:, NB] - obs[ii, kd]); Nt = obs[ii, kd]
    seqt = np.log1p(np.diff(P.cum0[rt], axis=1).astype(np.float32)); kt = kd.astype(np.int64)
    stt = np.column_stack([np.log(kt / 4.0), P.logfol[rt], P.verified[rt]]).astype(np.float32); allr = np.arange(n)
    dR = predict(fit(seq, k, st, yR, allr, a.seed + 50, a.epochs), seqt, kt, stt)
    dV = predict(fit(seq, k, st, yV, allr, a.seed + 50, a.epochs), seqt, kt, stt)
    sd = {"gru_remaining": dR, "gru_final": dV, "gru_final_minus_N": np.expm1(dV) - Nt}; tt = np.random.default_rng(a.seed).permutation(len(rt)); age = kd / 4.0
    disp = {str(q): {r: oracle_value(v, ben, q, tt) for r, v in sd.items()} for q in BUDGETS}
    late = age >= 12; tl = np.random.default_rng(a.seed + 1).permutation(int(late.sum()))
    disp["display >= 12 h"] = {r: oracle_value(v[late], ben[late], 0.1, tl) for r, v in sd.items()}
    print("displayed", {r: round(100 * v, 2) for r, v in disp["0.1"].items()}, {r: round(100 * v, 2) for r, v in disp["display >= 12 h"].items()}, flush=True)
    save("x_gru_targets.json", {"seed": a.seed, "epochs": a.epochs, "device": DEV, "draws": 1,
                                "model": "1-layer GRU (hidden 32) on log1p per-bin reposts up to the review bin + [log age, log followers, verified] -> MLP; MSE on log1p target",
                                "bench_remaining_spread": bench, "displayed_averted_reposts": disp, "seconds": T()})


if __name__ == "__main__":
    main()
