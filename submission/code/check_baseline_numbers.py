"""Task 0.4: compare the v11 paper's headline numbers with saved results and with the v12 reruns (tolerance 0.05 points)."""
import csv, json
from common import ART, RES

ROOT = ART.parents[2]
cs = json.loads((ART / "results/research-v6/cross-source/summary.json").read_text())
qs = json.loads((ART / "results/research-v6/queue-features/summary.json").read_text())
x = json.loads((RES / "x_main_age_velocity.json").read_text())
xm = json.loads((RES / "x_main.json").read_text())
xr = json.loads((RES / "x_refit.json").read_text())
qv = json.loads((RES / "queue_variants.json").read_text())

rows = []
def chk(q, paper, rerun, src):
    d = abs(paper - rerun); rows.append([q, paper, round(rerun, 3), round(d, 3), d <= 0.05 + 1e-9, src])

# Table 1, Twitter/Weibo (saved v6 cross-source summary)
names = {"size_so_far": "N", "full_terminal": "Vhat", "velocity": "recent", "age_velocity": "R2hat", "full_remaining": "Rhat", "oracle_terminal": "N(H)"}
paper = {"twitter": dict(N=51.8, Vhat=64.4, recent=75.6, R2hat=75.4, Rhat=77.2, **{"N(H)": 80.3}),
         "weibo": dict(N=64.6, Vhat=71.3, recent=82.9, R2hat=81.9, Rhat=82.8, **{"N(H)": 91.4})}
for s in ("twitter", "weibo"):
    r = cs["cells"][f"{s}-matched-false"]["budgets"]["0.1"]["rules"]
    for k, n in names.items():
        chk(f"Table1 {s} {n}", paper[s][n], round(100 * r[k]["oracle_normalized_value"]["point"], 1), "research-v6/cross-source")
# Table 1, X: saved x-r2-run, and the independent v12 rerun (b=0 replicate, one age draw)
px = dict(N=67.0, Vhat=82.2, conv=90.0, recent=91.1, R2hat=92.3, Rhat=92.9, **{"N(H)": 90.1})
a = x["rules"]; m = xm[0]["rules"]
for n, v in (("Vhat", a["pred_virality"]), ("conv", a["pred_virality_minus_N"]), ("R2hat", a["age_velocity"]), ("Rhat", a["pred_remaining"])):
    chk(f"Table1 x {n}", px[n], round(100 * v["capture@0.1"]["mean"], 1), "x-r2-run (10 draws)")
for n, k in (("N", "size_so_far"), ("recent", "velocity"), ("N(H)", "oracle_virality")):
    chk(f"Table1 x {n}", px[n], round(100 * m[k]["capture@0.1"]["mean"], 1), "x-r2-run x_main (10 draws)")
z = xr["measures"]["remaining"]["0.1"]
for n, k in (("N", "size"), ("Vhat", "V"), ("conv", "conv"), ("recent", "velocity"), ("R2hat", "R2"), ("Rhat", "R"), ("N(H)", "known_final")):
    rows.append([f"Table1 x {n} (v12 independent rerun, 1 draw)", px[n], round(100 * z[k]["point"], 2), round(abs(px[n] - 100 * z[k]["point"]), 2), "info", "v12 x_refit b=0"])
# Queue 10% (saved 3-seed summary) and the v12 seed-0 rerun
cell = [c for c in qs["cells"] if c["variant"] == "const" and c["capacity"] == 0.1 and c["lag_h"] == 0][0]
pq = dict(pred_remaining=96.39, pred_virality=87.35, size_so_far=69.81, age_velocity=95.48, velocity=94.77)
for k, v in pq.items():
    chk(f"Queue10 {k}", v, round(100 * cell["rules"][k]["vs_greedy"]["point"], 2), "research-v6/queue-features (3 seeds)")
b = qv["variants"]["base"]["remaining"]["0.1"]
for k, kk in (("pred_remaining", "R"), ("pred_virality", "V"), ("age_velocity", "R2"), ("velocity", "velocity"), ("size_so_far", "size")):
    rows.append([f"Queue10 {k} (v12 seed-0 rerun)", pq[k], round(100 * b[kk], 2), round(abs(pq[k] - 100 * b[kk]), 2), "info", "v12 queue_variants base"])

with (RES / "baseline_check.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["quantity", "paper", "rerun", "diff", "ok", "source"]); w.writerows(rows)
bad = [r for r in rows if r[4] is False]
print(len(rows), "rows;", len(bad), "failed"); [print(r) for r in rows]
