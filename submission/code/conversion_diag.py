"""When does subtracting observed reposts suffice? Error-to-remaining diagnostic (RQ2 follow-up).

V_hat - N = R + (V_hat - V): conversion ranks well when the terminal forecast's absolute error is small relative to
the remaining spread it must isolate. The diagnostic is the median of |V_hat - V| / max(R, 1) on held-out
(historical) data, computable before deployment. Reported with each setting's conversion share of the target gap.
Usage: python conversion_diag.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
import json
import numpy as np
from common import RES, learner, save, Timer
from cascade_rev import setup, score_set, DELAYS
from core import CFG

T = Timer(); out = {"seed": 20261113, "statistic": "median |V_hat - V| / max(R, 1), held-out", "settings": {}}
# rumour cascades: matched clock, 5 decision-age draws, cross-fitted terminal forecasts
for name in ("twitter", "weibo"):
    C, sc = setup(name, "C0"); vals = {"false": [], "all": []}
    for d in range(5):
        rng = np.random.default_rng([out["seed"], d, len(name)]); tau = rng.choice(DELAYS, C.n) * sc
        idx = np.arange(C.n); s, N = score_set(C, idx, idx, tau, 60 * sc, out["seed"] + d, C.V)
        ratio = np.abs(np.expm1(s["V"]) - C.V) / np.maximum(C.V - N, 1)
        for sub, m in (("false", C.labels == CFG["primary_label"]), ("all", np.ones(C.n, bool))):
            vals[sub].append(float(np.median(ratio[m])))
    for sub in vals:
        out["settings"][f"{name}-{sub}"] = {"error_to_remaining": float(np.mean(vals[sub]))}
    print(name, T(), flush=True)
# X never-displayed benchmark: one matched draw, 5-fold cross-fitted terminal forecast
from x_rev import panel, draw_tau, crossfit
from x_experiment import to_bin
P = panel(); n = len(P.U); rng = np.random.default_rng([20261111, 0, 23])
k = to_bin(draw_tau(P, rng, np.arange(n))); X, N, vel, R = P.at(P.U, k)
fold = np.random.default_rng(out["seed"]).integers(0, 5, n); vh = np.expm1(crossfit(X, N + R, fold, out["seed"]))
out["settings"]["x"] = {"error_to_remaining": float(np.median(np.abs(vh - (N + R)) / np.maximum(R, 1)))}
# queue: seed-0 terminal model trained on pre-2024 posts, scored on the 2024 queue posts at 4 sampled ages
import queue_rev as Q, x_queue as L
# historical only: cross-fitted on the pre-2024 training posts (grouped by post), no 2024 outcomes used
S = Q.state(); Xt, Nt, Vt, Rt = L.training_rows(S["P"], S["tr"], np.random.default_rng(L.CFG["seed"]))
post = np.repeat(np.arange(len(S["tr"])), 4); fq = np.random.default_rng(out["seed"]).integers(0, 5, len(S["tr"]))[post]
vq = np.expm1(crossfit(Xt, Vt, fq, out["seed"]))
out["settings"]["queue"] = {"error_to_remaining": float(np.median(np.abs(vq - Vt) / np.maximum(Rt, 1))), "data": "pre-2024 training posts, cross-fitted"}
# conversion share of the target gap (10% budget/capacity), from the result files
cr = json.loads((RES / "cascade_refit.json").read_text())["sources"]; ca = json.loads((RES / "cascade_refit_all.json").read_text())["sources"]
xr = json.loads((RES / "x_refit.json").read_text())["measures"]["remaining"]["0.1"]; qr = json.loads((RES / "queue_refit.json").read_text())["caps"]["0.1"]
share = lambda z, key: z["conversion"][key] / z["target_gap"][key]
for name in ("twitter", "weibo"):
    out["settings"][f"{name}-false"]["conversion_share"] = share(cr[name]["measures"]["remaining"]["0.1"], "mean")
    out["settings"][f"{name}-all"]["conversion_share"] = share(ca[name]["0.1"], "mean")
out["settings"]["x"]["conversion_share"] = share(xr, "mean"); out["settings"]["queue"]["conversion_share"] = share(qr, "point")
z = [out["settings"][k] for k in ("x", "queue", "twitter-all", "weibo-all")]  # non-overlapping settings only
r = lambda a: np.argsort(np.argsort(a))
out["spearman_settings"] = ["x", "queue", "twitter-all", "weibo-all"]; out["note"] = "descriptive association across settings; the criterion was formulated after inspecting these settings"
out["spearman"] = float(np.corrcoef(r([s["error_to_remaining"] for s in z]), r([s["conversion_share"] for s in z]))[0, 1])
out["seconds"] = T(); save("conversion_diagnostic.json", out)
for k_, s in out["settings"].items(): print(k_, round(s["error_to_remaining"], 2), round(s["conversion_share"], 2))
print("spearman", round(out["spearman"], 3))
