"""Observed tempo of the real cascades, and the matched-clock scale factor.

half_life_36h_pooled_min: the time by which half of all events of the first 36 hours have
occurred, pooled over the cascades of the primary subset. matched_scale = that half-life
divided by the same statistic on the untreated X posts (7.75 h at 15-minute resolution).
Also computes the Spearman correlation (average ranks) between note delay and first-hour
reposts among noted X posts with delays under 36 hours.
"""
import json, os
import numpy as np
from core import Cascades, CFG, RES, PROC

# reference: the same pooled 36-hour half-life measured on the untreated X posts
REF_HALF_LIFE_MIN = json.load(open(os.path.join(RES, "prep_x_stats.json")))["untreated_pooled_half_life_36h_hours"] * 60


def main():
    out = {}
    for name in ["twitter", "weibo"]:
        C = Cascades(name)
        d = {}
        for sub, idx in {"false": np.where(C.labels == CFG["primary_label"])[0], "all": np.arange(C.n)}.items():
            ev = np.concatenate([C.times(i) for i in idx])
            w = ev[ev <= 36 * 60]
            per = np.array([np.median(C.times(i)[C.times(i) <= 36 * 60]) for i in idx if (C.times(i) <= 36 * 60).any()])
            h = float(np.median(w))
            d[sub] = {"n_cascades": int(len(idx)), "n_events": int(len(ev)),
                      "size_quantiles": {str(q): float(np.quantile(C.V[idx], q)) for q in [0, 0.25, 0.5, 0.75, 1]},
                      "half_life_36h_pooled_min": h, "matched_scale": h / REF_HALF_LIFE_MIN,
                      "half_life_36h_per_cascade_median_min": float(np.median(per)),
                      "share_events_after_hours": {str(hh): float((ev > hh * 60).mean()) for hh in [1, 4, 16, 36, 72]}}
        out[name] = d
    from scipy.stats import spearmanr
    z = np.load(os.path.join(PROC, "x_panel.npz"))
    m = (z["group"] == "treated") & (z["delay_h"] < 36)
    out["x_spearman_delay_first_hour"] = float(spearmanr(z["delay_h"][m], z["counts"][m][:, :4].sum(1)).statistic)
    out["ref_half_life_min"] = REF_HALF_LIFE_MIN
    json.dump(out, open(os.path.join(RES, "descriptives.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


def compare_groups():
    """Observable covariates of untreated and noted X posts (for the protocol section)."""
    z = np.load(os.path.join(PROC, "x_panel.npz"))
    out = {}
    for g in ["untreated", "treated"]:
        m = z["group"] == g
        c = z["counts"][m]
        out[g] = {"n": int(m.sum()), "median_followers": float(np.median(z["followers"][m])), "share_verified": float(z["verified"][m].mean()),
                  "median_first_hour_reposts": float(np.median(c[:, :4].sum(1))), "median_reposts_36h": float(np.median(c.sum(1))),
                  "median_flag_hours": float(np.nanmedian(z["flag_h"][m]))}
    d = json.load(open(os.path.join(RES, "descriptives.json")))
    d["x_groups"] = out
    json.dump(d, open(os.path.join(RES, "descriptives.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
    compare_groups()
