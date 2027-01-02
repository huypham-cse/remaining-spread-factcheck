"""Decompose the gap between the notes actually shown and the queue rules (run after x_queue.py).

On the January-June 2024 queue population: value of the notes actually shown at their real
display times (as in x_queue.py), and value of the same posts had each been shown a fixed lag
after its flag (the calibrated lag), which keeps Community Notes' selection and removes its
timing. Values are shares of all post-flag reposts, constant rho = 0.461.
"""
import json, os
import numpy as np
from core import PROC, RES
from x_experiment import Panel, NB
from x_queue import build_population, SPLIT, RHO_CONST


def main():
    P = Panel()
    z = np.load(os.path.join(PROC, "x_panel.npz"))
    P.flag_h = z["flag_h"]
    cf = dict(np.load(os.path.join(PROC, "x_noted_cf.npz")))
    created = z["created_s"].astype(np.int64)
    rows, cum, kdisp, treated, _, _ = build_population(P, z, cf, SPLIT, created.max() + 1)
    Q = json.load(open(os.path.join(RES, "x_queue.json")))
    lag = int(round(Q["info"]["lag_calibrated_h"] * 4))
    n = len(rows); ar = np.arange(n)
    V = cum[:, NB]
    kflag = np.ceil(P.flag_h[rows] * 4).astype(int)
    R_flag = (V - cum[ar, np.minimum(kflag, NB)]).sum()
    real = np.where(treated & (kdisp < NB), V - cum[ar, np.minimum(kdisp + 1, NB)], 0.0)
    fixed = np.where(treated, V - cum[ar, np.minimum(kflag + 1 + lag, NB)], 0.0)
    real_delay_after_flag = (P.delay_h[rows] - P.flag_h[rows])[treated]
    out = {"lag_h": lag / 4, "n_noted": int(treated.sum()),
           "cn_observed_averted": float(RHO_CONST * real.sum() / R_flag),
           "cn_selection_fixed_lag_averted": float(RHO_CONST * fixed.sum() / R_flag),
           "cn_display_after_flag_h_quantiles": {str(q): float(np.quantile(real_delay_after_flag, q)) for q in [0.25, 0.5, 0.75, 0.9]},
           "cn_share_displayed_after_window": float((kdisp[treated] >= NB).mean())}
    Q["info"]["cn_decomposition"] = out
    json.dump(Q, open(os.path.join(RES, "x_queue.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
