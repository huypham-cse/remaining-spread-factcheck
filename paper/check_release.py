"""Check the reported main tables from public aggregate files. No fitting or writes."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SUB = ROOT / "submission/results"


def read(path):
    return json.loads(path.read_bytes())


def checked(rows, expected, name):
    actual = [[format(x * 100, ".1f") for x in row] for row in rows]
    if actual != expected:
        raise ValueError(f"{name}: computed {actual}, expected {expected}")
    print(name, "OK", sum(map(len, actual)), "numbers")


def check(weekly=False):
    # Expected strings are transcriptions of the published cells, used only for assertions.
    main = read(SUB / "benefit.json")
    rem, fin, conv = "Predicted remaining", "Predicted final size", "Final size minus observed"
    cols = ["Reposts so far", fin, conv, "Last-hour reposts", "Age + last hour (remaining)",
            rem, "Counterfactual remaining (oracle-free)"]
    strata = list(main["display_age_strata_10pct"].values())
    assert main["n_posts"] == sum(s["n"] for s in strata) == 27307
    assert [s["n"] for s in strata] == [5313, 7652, 14342]
    def score(m, k, q="0.1"):
        return m["budgets"][q]["rules"][k]["oracle_share"]
    rows = [[score(main, k, "0.02"), score(main, k), *(s[k] for s in strata)] for k in cols]
    checked(rows, [x.split() for x in (
        "36.2 59.6 79.2 78.4 60.2", "62.7 76.2 87.8 84.0 70.3",
        "81.4 87.3 89.3 85.5 87.6", "79.6 85.8 88.4 86.4 84.8",
        "82.9 87.4 88.6 86.2 87.4", "82.6 87.8 89.2 86.0 87.4",
        "85.3 88.8 90.9 87.7 88.1")], "Table 1")
    qdir = RESULTS / "research-v6/queue-features"
    cells = read(qdir / "summary.json")["cells"]
    if weekly:
        sys.path.insert(0, str(ROOT / "code"))
        from research_queue_features_v6 import aggregate
        runs = [read(qdir / f"seed-{i}-{c['variant']}-c{c['capacity']:g}-l{c['lag_h']:g}.json")
                for c in cells for i in range(3)]
        assert aggregate(runs)["cells"] == cells
        print("Queue aggregation OK", len(runs), "seed files,", len(cells), "cells")
    def queue(k, cap=.1, lag=0):
        c, = [c for c in cells if (c["variant"], c["capacity"], c["lag_h"]) == ("const", cap, lag)]
        return c["rules"][k]["vs_greedy"]["point"]
    policies = ("fifo", "random", "followers", "size_so_far", "pred_virality",
                "pred_virality_pois_minus_N", "velocity", "hoarc", "age_velocity", "pred_remaining")
    checked([[queue(k, .02), queue(k), queue(k, .1, 7)] for k in policies],
            [x.split() for x in ("0.0 0.1 0.2", "4.7 12.4 12.4", "28.7 36.5 36.2",
                                 "55.4 69.8 65.9", "77.5 87.4 82.9", "83.7 95.9 91.8",
                                 "91.8 94.8 89.6", "92.7 95.6 90.5", "85.1 95.5 91.0",
                                 "93.0 96.4 92.1")], "Table 2")
    rows = []
    def entry(r, v, interval=()):
        rows.append([r, v, r - v, *interval])
    entry(score(main, rem), score(main, fin),
          read(SUB / "benefit_refit.json")["summary"]["0.1"]["reuse_cost"])
    t = read(SUB / "benefit_temporal.json")["values"]["0.1"]
    entry(t["rem"], t["fin"])
    for variant in ["plain", "single"]:
        m = read(SUB / f"benefit_cf_cum_{variant}.json")
        entry(score(m, rem), score(m, fin), m["budgets"]["0.1"]["intervals"]["remaining_minus_final"])
    g = read(SUB / "x_gru_targets.json")["displayed_averted_reposts"]["0.1"]
    entry(g["gru_remaining"], g["gru_final"])
    x = read(RESULTS / "x_main.json")[0]
    assert x["n"] == 193938
    def interval(z):
        return z["measures"]["remaining"]["0.1"]["target_gap"]["ci95"]
    entry(*(x["rules"][k]["capture@0.1"]["mean"] for k in ("pred_remaining", "pred_virality")),
          interval(read(SUB / "x_refit.json")))
    cross = read(RESULTS / "research-v6/cross-source/summary.json")["cells"]
    for source in ("twitter", "weibo"):
        c = cross[source + "-matched-false"]["budgets"]["0.1"]["rules"]
        entry(*(c[k]["oracle_normalized_value"]["point"] for k in ("full_remaining", "full_terminal")),
              interval(read(SUB / "cascade_refit.json")["sources"][source]))
    entry(queue("pred_remaining"), queue("pred_virality"),
          read(SUB / "queue_refit.json")["caps"]["0.1"]["target_gap"]["ci95"])
    for name, row in zip(["Main", "Temporal", "Plain", "Single", "GRU", "X", "Twitter", "Weibo", "Queue"], rows):
        print(name, " ".join(f"{100*x:.8f}" for x in row))
    checked(rows, [x.split() for x in (
        "87.8 76.2 11.6 10.3 12.8", "89.5 81.0 8.5", "75.6 66.8 8.8 7.5 10.3",
        "59.0 52.0 7.1 5.5 9.0", "87.7 76.7 11.0", "92.9 82.2 10.7 10.4 11.2",
        "77.2 64.4 12.8 3.2 26.1", "82.8 71.3 11.6 4.6 20.5", "96.4 87.4 9.0 8.1 9.7")],
            "Table 3")
    for cap in (.02, .1):
        v = queue("pred_virality", cap)
        print("Queue recovery", cap, (queue("pred_virality_pois_minus_N", cap) - v)
              / (queue("pred_remaining", cap) - v))
    for b in main["display_fine_bins_10pct"]:
        print("S2", b["n"], "cost (pp)", (b[rem]-b[fin])*100, "recovery", (b[conv]-b[fin])/(b[rem]-b[fin]))
    for m in (main, read(SUB / "benefit_cf_cum_plain.json"), read(SUB / "benefit_cf_cum_single.json")):
        print("Figure 2", m["path"], [(s[rem]-s[fin])*100 for s in m["display_age_strata_10pct"].values()])
    a = read(RESULTS / "rerun-20261011/x_effects.json")["noted_biascorr_xfit"]
    print("S9.3 paired post bootstrap", a["paired"]["pred_remaining-pred_virality@0.1"])
    print("S9.3 donor-aware", a["otsu_rai"]["paired10"]["pred_remaining-pred_virality"])
    sim = read(RESULTS / "acceptance-v2/inference/simulation_summary.json")
    assert len(sim["results"]) == 14 and sum(s["replicates"] for s in sim["results"]) == 2800
    print("S10: 14 configurations and 2,800 simulated datasets")
    s = read(RESULTS / "research-v5/riskset/timing_audit.json")
    assert (s["primary_full_rows"], s["sample_rows"], s["sample_unique_posts"]) == (7729542, 166737, 80729)
    assert read(RESULTS / "research-v5/external/metadata-audit.json")["rows"] == 39586
    print("S10: opportunity, sample, post and external metadata counts OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weekly", action="store_true", help="Also recompute the queue grid from seed files")
    check(ap.parse_args().weekly)
