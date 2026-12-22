"""How far does the value measure (estimated averted reposts) depart from remaining spread?
For each counterfactual construction: share of the no-note remaining spread that notes averted, overall and by
display delay; rank correlation between averted reposts and no-note remaining spread; overlap of their top deciles.
A constant share and an overlap of 1 would make the measure a rescaled remaining spread.
Usage: python benefit_value_check.py"""
import numpy as np
from scipy.stats import spearmanr
from common import ART, save
from x_rev import panel
from x_experiment import NB

BINS = ((0, 6), (6, 12), (12, 18), (18, 24), (24, 37))
P = panel(); z = np.load(ART / "results/rerun-20261011/x_noted_cf_rerun.npz")
rows, k = z["rows"], z["k_display"]; ii = np.arange(len(rows)); obs = P.cum0[rows].astype(float); age = k / 4.0; out = {}
for name in ("cf_cum", "cf_cum_plain", "cf_cum_single"):
    cf = z[name].astype(float); rem = cf[:, NB] - cf[ii, k]; ben = rem - (obs[:, NB] - obs[ii, k]); K = len(ben) // 10
    top = lambda v: set(np.argsort(-v, kind="stable")[:K])
    out[name] = {"averted_share": float(ben.sum() / rem.sum()), "spearman": float(spearmanr(ben, rem)[0]),
                 "top_decile_overlap": len(top(ben) & top(rem)) / K,
                 "by_delay": [{"lo": lo, "hi": hi, "n": int(m.sum()), "averted_share": float(ben[m].sum() / rem[m].sum())}
                              for lo, hi in BINS for m in [(age >= lo) & (age < hi)]]}
    print(name, round(out[name]["averted_share"], 3), round(out[name]["spearman"], 3), out[name]["top_decile_overlap"],
          [round(b["averted_share"], 3) for b in out[name]["by_delay"]])
save("benefit_value_check.json", out)
