"""Write paper/numbers_v12.tex (LaTeX macros) and results/ci_summary.csv from the v12 result files. No fitting."""
import csv, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"; PAPER = HERE.parent / "paper"
J = lambda n: json.loads((RES / n).read_text())
macros = {}


def pp(x): return f"{100 * x:.2f}"
def p1(x): return f"{100 * x:.1f}"
def rng(ci): return f"$[{100 * ci[0]:.2f},{100 * ci[1]:.2f}]$"


def put(name, val): macros[name] = val


rows = []
cr = J("cascade_refit.json"); xr = J("x_refit.json"); qr = J("queue_refit.json"); qv = J("queue_variants.json")
ck = J("cascade_clocks.json"); xs = J("x_strong.json")

# Task 2.1: refit intervals, 10% budget, remaining spread
for src, tag in (("twitter", "Tw"), ("weibo", "Wb")):
    m = cr["sources"][src]["measures"]["remaining"]["0.1"]
    for k, nm in (("target_gap", "Target"), ("feature_gap", "Feature"), ("contrast", "Contrast"), ("conversion", "Conv"), ("residual", "Resid")):
        put(f"{tag}Refit{nm}", rng(m[k]["ci95"])); put(f"{tag}Refit{nm}Share", p1(m[k]["share_pos"]))
        rows.append([src, "10%", k, m[k]["mean"], *m[k]["ci95"], m[k]["share_pos"]])
m = xr["measures"]["remaining"]["0.1"]
for k, nm in (("target_gap", "Target"), ("feature_gap", "Feature"), ("contrast", "Contrast"), ("conversion", "Conv"), ("residual", "Resid")):
    put(f"XRefit{nm}", rng(m[k]["ci95"])); put(f"XRefit{nm}Share", p1(m[k]["share_pos"]))
    rows.append(["x", "10%", k, m[k]["mean"], *m[k]["ci95"], m[k]["share_pos"]])
for cap, tag in (("0.1", "Ten"), ("0.02", "Two")):
    c = qr["caps"][cap]
    for k, nm in (("target_gap", "Target"), ("feature_gap", "Feature"), ("contrast", "Contrast"), ("conversion", "Conv"), ("residual", "Resid"), ("R2_minus_velocity", "TwoVel")):
        put(f"QRefit{tag}{nm}", rng(c[k]["ci95"])); put(f"QRefit{tag}{nm}Pt", pp(c[k]["point"]))
        rows.append(["queue", cap, k, c[k]["point"], *c[k]["ci95"], c[k]["share_pos"]])
put("QRefitB", str(qr["n_boot"])); put("XRefitB", str(xr["n_boot"])); put("CascRefitB", str(cr["n_boot"]))

# Task 2.2: clocks, false subsets, 10%
tmin, fmax, shares = 1e9, -1e9, []
c3 = []
for src in ("twitter", "weibo"):
    for c, cell in ck["sources"][src].items():
        if c.startswith("C3"):  # life-cycle-matched ages: reported separately (mechanism check)
            c3 += [abs(cell[s]["0.1"]["target_gap"]["mean"]) for s in ("false", "all")]
            continue
        for sub in ("false", "all"):
            z = cell[sub]["0.1"]; tmin = min(tmin, z["target_gap"]["mean"]); fmax = max(fmax, z["feature_gap"]["mean"])
            shares.append(z["share_target_gt_feature"])
put("ClockTargetMin", pp(tmin)); put("ClockFeatureMax", pp(fmax)); put("ClockShareMin", f"{100 * min(shares):.0f}")
put("ClockCells", str(len(shares))); put("ClockCthreeMax", pp(max(c3)))

# Task 2.3: alternative measures (target gap min / feature gap max across sources incl. queue, 10%)
alt_t, alt_f = [], []
for g in ("disc6", "disc12", "short6"):
    for src in ("twitter", "weibo"):
        z = cr["sources"][src]["measures"][g]["0.1"]; alt_t.append(z["target_gap"]["mean"]); alt_f.append(z["feature_gap"]["mean"])
    z = xr["measures"][g]["0.1"]; alt_t.append(z["target_gap"]["mean"]); alt_f.append(z["feature_gap"]["mean"])
    z = qv["variants"]["base"][g]["0.1"]; alt_t.append(z["R"] - z["V"]); alt_f.append(z["R"] - z["R2"])
put("AltTargetMin", pp(min(alt_t))); put("AltFeatureMax", pp(max(alt_f)))
pk = [cr["sources"][s]["precision_at_k"]["0.1"] for s in ("twitter", "weibo")] + [xr["precision_at_k"]["0.1"]]
put("PrecTargetMin", pp(min(z["R"]["mean"] - z["V"]["mean"] for z in pk))); put("PrecFeatureMax", pp(max(z["R"]["mean"] - z["R2"]["mean"] for z in pk)))

# Task 2.4: queue variants
b = qv["variants"]["base"]["remaining"]
for v, tag in (("base", "Base"), ("drop_boundary", "Drop"), ("no_author", "NoAuth")):
    z = qv["variants"][v]["remaining"]
    for cap, ct in (("0.1", "Ten"), ("0.02", "Two")):
        for p in ("R", "V", "conv", "R2", "velocity"):
            put(f"QV{tag}{ct}{p.replace('2', 'two').replace('conv', 'Conv').replace('velocity', 'Vel')}", pp(z[cap][p]))
for v, tag in (("drop_boundary", "Drop"), ("no_author", "NoAuth")):  # largest change of the full model at any capacity
    put(f"Q{tag}MaxDiff", pp(max(abs(qv["variants"][v]["remaining"][c]["R"] - b[c]["R"]) for c in b)))
cd = J("conversion_diagnostic.json"); ca = J("cascade_refit_all.json")["sources"]
for key, tag in (("twitter-all", "Tw"), ("weibo-all", "Wb"), ("x", "X"), ("queue", "Q")):
    put(f"Diag{tag}", f"{cd['settings'][key]['error_to_remaining']:.2f}"); put(f"Diag{tag}Share", f"{100 * cd['settings'][key]['conversion_share']:.0f}")
put("DiagRho", f"{cd['spearman']:.2f}".replace("-", "$-$")); put("DiagN", str(len(cd["spearman_settings"])))
for src, tag in (("twitter", "Tw"), ("weibo", "Wb")):
    for k, nm in (("conversion", "Conv"), ("residual", "Resid"), ("target_gap", "Target")):
        put(f"{tag}AllRefit{nm}", rng(ca[src]["0.1"][k]["ci95"]))
put("QDropMaxDiffAll", pp(max(abs(qv["variants"]["drop_boundary"]["remaining"][c][p] - b[c][p]) for c in b for p in ("R", "V", "conv", "R2", "velocity"))))
qi = J("queue_imputation.json")["variants"]; ref = qi["corrected_K20"]
put("QImpMaxDiff", pp(max(abs(z[c][p] - ref[c][p]) for z in qi.values() for c in ref for p in ("R", "V", "conv", "R2", "velocity"))))
put("QDropTrain", f"{qv['variants']['drop_boundary']['n_train_posts']:,}".replace(",", "{,}"))

# Task 2.5a: stronger models on X
v = xs["values"]["0.1"]
for r in v:
    put("XS" + r.replace("_", "").replace("2", "two"), pp(v[r]["mean"]))
gr = J("x_gru.json")["values"]["0.1"]
put("XGru", pp(gr["gru"])); put("XGruR", pp(gr["R"])); put("XGruRtwo", pp(gr["R2"]))
put("XSBestGain", pp(max(v[r]["mean"] for r in ("R", "R_big", "R_hist", "R_hist_big")) - v["R2"]["mean"]))

# Main-text numbers from the archived primary results (Task 3.1): one source for abstract/Results/Section 5
from common import ART
ROOT = ART.parents[2]
qs = json.loads((ART / "results/research-v6/queue-features/summary.json").read_text())
cell = lambda cap, lag=0: [c for c in qs["cells"] if c["variant"] == "const" and c["capacity"] == cap and c["lag_h"] == lag][0]["rules"]
v = lambda r: r["vs_greedy"]["point"]
q10, q2, q5, q10l = cell(0.1), cell(0.02), cell(0.05), cell(0.1, 7)
put("QTarget", pp(v(q10["pred_remaining"]) - v(q10["pred_virality"]))); put("QFeature", pp(v(q10["pred_remaining"]) - v(q10["age_velocity"])))
put("QHoarc", pp(v(q10["hoarc"]))); put("QDecayed", pp(v(q10["hawkes"])))
put("QTwoFull", pp(v(q2["pred_remaining"]))); put("QTwoVelocity", pp(v(q2["velocity"])))
put("QLagRetention", pp(v(q10l["age_velocity"]) / v(q10l["pred_remaining"])))
put("QTwoConvShare", f"{100 * (v(q2['pred_virality_pois_minus_N']) - v(q2['pred_virality'])) / (v(q2['pred_remaining']) - v(q2['pred_virality'])):.0f}")
put("QConvShare", f"{100 * (v(q10['pred_virality_pois_minus_N']) - v(q10['pred_virality'])) / (v(q10['pred_remaining']) - v(q10['pred_virality'])):.0f}")
xa = json.loads((RES / "x_main_age_velocity.json").read_text())["rules"]
g = lambda k: xa[k]["capture@0.1"]["mean"]
put("XFull", pp(g("pred_remaining"))); put("XTerminal", pp(g("pred_virality"))); put("XSimple", pp(g("age_velocity")))
put("XTarget", pp(g("pred_remaining") - g("pred_virality"))); put("XFeature", pp(g("pred_remaining") - g("age_velocity")))
cv = json.loads((ART / "results/research-v10/converted-terminal/summary.json").read_text())["cells"]
for src, tag in (("twitter", "Tw"), ("weibo", "Wb")):
    P = cv[f"{src}-matched-false"]["budgets"]["0.1"]["paired"]
    put(f"{tag}ConvShare", f"{100 * P['converted_terminal-full_terminal']['point'] / P['full_remaining-full_terminal']['point']:.0f}")
put("XConvShare", f"{100 * (g('pred_virality_minus_N') - g('pred_virality')) / (g('pred_remaining') - g('pred_virality')):.0f}")

# refit replicates are an independent reimplementation (new seeds): distance of their means from the primary estimates
csum = json.loads((ART / "results/research-v6/cross-source/summary.json").read_text())["cells"]
gaps = []
for src in ("twitter", "weibo"):
    P_ = csum[f"{src}-matched-false"]["budgets"]["0.1"]["paired"]; m_ = cr["sources"][src]["measures"]["remaining"]["0.1"]
    gaps += [abs(P_["full_remaining-full_terminal"]["oracle_normalized_value_difference"]["point"] - m_["target_gap"]["mean"]),
             abs(P_["full_remaining-age_velocity"]["oracle_normalized_value_difference"]["point"] - m_["feature_gap"]["mean"])]
m_ = xr["measures"]["remaining"]["0.1"]
gaps += [abs(g("pred_remaining") - g("pred_virality") - m_["target_gap"]["mean"]), abs(g("pred_remaining") - g("age_velocity") - m_["feature_gap"]["mean"])]
put("RefitMeanMaxDiff", pp(max(gaps)))
put("DiagRhoFour", f"{J('conversion_diagnostic.json')['spearman']:.1f}".replace("-", "$-$"))

# point-process baseline, 2x2 cell, past-exposure value, decision-age strata (seismic_rev.py)
se = J("seismic.json")
cells = {"twitter": se["sources"]["twitter"]["false"], "weibo": se["sources"]["weibo"]["false"], "x": se["sources"]["x"]["all"]}
sg = {k: v["0.1"]["seismic"] - v["0.1"]["seismic_final"] for k, v in cells.items()}
put("SeisGapMin", f"{100 * min(sg.values()):.0f}"); put("SeisGapMax", f"{100 * max(sg.values()):.0f}")
put("SeisTruncMax", f"{100 * max(abs(v['0.1']['seismic_final_H'] - v['0.1']['seismic_final']) for v in cells.values()):.1f}")
for k, tag in (("twitter", "Tw"), ("weibo", "Wb"), ("x", "X")):
    put(f"Seis{tag}Rem", p1(cells[k]["0.1"]["seismic"])); put(f"Seis{tag}Fin", p1(cells[k]["0.1"]["seismic_final"]))
vg = [v["0.1"]["R2"] - v["0.1"]["V2"] for v in cells.values()]
put("VtwoGapMin", f"{100 * min(vg):.1f}"); put("VtwoGapMax", f"{100 * max(vg):.1f}")
def cross(al):  # smallest alpha at which the terminal forecast overtakes the remaining forecast (linear interpolation)
    xs = sorted(al, key=float)
    for a0, a1 in zip(xs, xs[1:]):
        d0, d1 = al[a0]["V"] - al[a0]["R"], al[a1]["V"] - al[a1]["R"]
        if d0 < 0 <= d1:
            return float(a0) + (float(a1) - float(a0)) * (-d0) / (d1 - d0)
    return None
cr_ = [cross(v["alpha"]) for v in list(cells.values()) + [se["sources"]["twitter"]["all"], se["sources"]["weibo"]["all"]]]
put("AlphaMin", f"{min(cr_):.2f}"); put("AlphaMax", f"{max(cr_):.2f}")
st = se["x_age_strata"]
put("AgeLateGap", pp(st[">=6h"]["R"] - st[">=6h"]["V"])); put("AgeEarlyGap", pp(st["1-6h"]["R"] - st["1-6h"]["V"]))

if (RES / "x_tuned.json").exists() and (RES / "queue_observed.json").exists():
    xt = J("x_tuned.json")["values"]["0.1"]; qo = J("queue_observed.json")
    put("TunedTarget", pp(xt["R"] - xt["V"])); put("TunedFeature", pp(xt["R"] - xt["R2"]))
    put("ObsTenTarget", pp(qo["0.1"]["R"] - qo["0.1"]["V"])); put("ObsTenFeature", pp(qo["0.1"]["R"] - qo["0.1"]["R2"]))
    put("ObsN", f"{qo['n_posts']:,}".replace(",", "{,}"))
if (RES / "x_temporal.json").exists():
    xp = J("x_temporal.json")
    put("TempTarget", pp(xp["values"]["0.1"]["R"] - xp["values"]["0.1"]["V"])); put("TempFeature", pp(xp["values"]["0.1"]["R"] - xp["values"]["0.1"]["R2"]))
    put("TempTargetMin", pp(min(xp["per_split_gaps"]["0.1"]["target_gap"])))
if (RES / "queue_r2loss.json").exists():
    ql = J("queue_r2loss.json")["remaining"]
    put("QPoisTwo", f"{100 * ql['0.02']['R2']:.1f}"); put("QPoisFive", f"{100 * ql['0.05']['R2']:.1f}")

if (RES / "diag_synth.json").exists():
    ds = J("diag_synth.json"); bb = ds["by_ratio_bin"]
    put("SynthLow", f"{100 * min(bb['0-0.25']['median_recovery'], bb['0.25-0.5']['median_recovery']):.0f}")
    put("SynthMid", f"{100 * min(bb['0.5-0.75']['median_recovery'], bb['0.75-1']['median_recovery']):.0f}")
    put("SynthHigh", f"{100 * max(bb['1-1.5']['median_recovery'], bb['1.5-inf']['median_recovery']):.0f}")
    put("SynthRho", f"{ds['spearman_all']:.2f}".replace("-", "$-$")); put("SynthCells", str(len(ds["cells"])))
if (RES / "queue_decay.json").exists():
    qd = J("queue_decay.json"); hs = [k for k in qd if k.startswith("effect_half_life")]
    tg = [qd[h]["0.1"]["R"] - qd[h]["0.1"]["V"] for h in hs]; fg = [qd[h]["0.1"]["R"] - qd[h]["0.1"]["R2"] for h in hs]
    put("DecayTargetMin", pp(min(tg))); put("DecayTargetMax", pp(max(tg))); put("DecayFeatureMax", pp(max(fg)))

sts = [("iid", "diag_synth.json")] + [(s_, f"diag_synth_{s_}.json") for s_ in ("remaining", "agescaled", "shrink")]
if all((RES / fn).exists() for _, fn in sts):
    zs = {s_: J(fn) for s_, fn in sts}
    low = [z["by_ratio_bin"]["0-0.25"]["median_recovery"] for z in zs.values() if z["by_ratio_bin"]["0-0.25"]["n"]]
    high = [z["by_ratio_bin"][b]["median_recovery"] for z in zs.values() for b in ("1-1.5", "1.5-inf") if z["by_ratio_bin"][b]["n"]]
    put("StructN", str(len(zs))); put("StructCells", f"{sum(len(z['cells']) for z in zs.values()):,}".replace(",", "{,}"))
    put("StructLow", f"{100 * min(low):.0f}"); put("StructHigh", f"{100 * max(high):.0f}")

cdx = J("conversion_diagnostic.json")["settings"]
sh = [cdx[k]["conversion_share"] for k in ("x", "queue", "twitter-all")]
put("DiagShareMin", f"{100 * min(sh):.0f}"); put("DiagShareMax", f"{100 * max(sh):.0f}"); put("DiagShareWb", f"{100 * cdx['weibo-all']['conversion_share']:.0f}")
stn = J("seismic.json")["x_age_strata"]
put("AgeLateShare", f"{100 * stn['>=6h']['n'] / sum(v['n'] for v in stn.values()):.0f}")

if (RES / "observed_forecasts.json").exists():
    ofc = J("observed_forecasts.json"); t10 = [c for c in ofc["cells"] if c["budget"] == 0.1]
    hi_ = [c["recovery"] for c in t10 if c["ratio"] > 1]; mid_ = [c["recovery"] for c in t10 if 0.25 <= c["ratio"] <= 1]
    put("ObsCells", str(len(t10))); put("ObsRho", f"{ofc['spearman_10pct']:.2f}".replace("-", "$-$"))
    put("ObsHighN", str(len(hi_))); put("ObsHighMax", f"{100 * max(hi_):.0f}")
    put("ObsMidMin", f"{100 * min(mid_):.0f}".replace("-", "$-$")); put("ObsMidMax", f"{100 * max(mid_):.0f}")
    put("ObsMinRatio", f"{min(c['ratio'] for c in t10):.2f}")

if (RES / "benefit.json").exists():
    bj = J("benefit.json"); b10 = bj["budgets"]["0.1"]; r10 = b10["rules"]; b2 = bj["budgets"]["0.02"]["rules"]
    sh = lambda r, rr=r10: 100 * rr[r]["oracle_share"]
    put("BenN", f"{bj['n_posts']:,}".replace(",", "{,}")); put("BenMedH", f"{bj['median_display_h']:.1f}")
    put("BenRem", f"{sh('Predicted remaining'):.1f}"); put("BenFin", f"{sh('Predicted final size'):.1f}")
    put("BenTarget", f"{sh('Predicted remaining') - sh('Predicted final size'):.1f}"); put("BenTargetCI", rng(b10["intervals"]["remaining_minus_final"]))
    put("BenConv", f"{sh('Final size minus observed'):.1f}")
    put("BenConvShare", f"{100 * (sh('Final size minus observed') - sh('Predicted final size')) / (sh('Predicted remaining') - sh('Predicted final size')):.0f}")
    put("BenTwo", f"{sh('Age + last hour (remaining)'):.1f}"); put("BenFeature", f"{sh('Predicted remaining') - sh('Age + last hour (remaining)'):.1f}")
    put("BenVel", f"{sh('Last-hour reposts'):.1f}"); put("BenCeil", f"{sh('Counterfactual remaining (oracle-free)'):.1f}")
    put("BenTwoTarget", f"{sh('Predicted remaining', b2) - sh('Predicted final size', b2):.1f}")
    put("BenTwoRem", f"{sh('Predicted remaining', b2):.1f}"); put("BenTwoTwo", f"{sh('Age + last hour (remaining)', b2):.1f}"); put("BenTwoVel", f"{sh('Last-hour reposts', b2):.1f}")

for pth, tag in (("cf_cum_plain", "Plain"), ("cf_cum_single", "Single")):
    if (RES / f"benefit_{pth}.json").exists():
        bq = J(f"benefit_{pth}.json")["budgets"]["0.1"]; rr = bq["rules"]
        put(f"Ben{tag}Target", f"{100 * (rr['Predicted remaining']['oracle_share'] - rr['Predicted final size']['oracle_share']):.1f}")
        put(f"Ben{tag}TargetCI", rng(bq["intervals"]["remaining_minus_final"]))

if (RES / "benefit.json").exists() and "display_age_strata_10pct" in J("benefit.json"):
    sbt = J("benefit.json")["display_age_strata_10pct"]
    for nm, tag in (("display < 6 h", "Early"), ("display 6-12 h", "Mid"), ("display >= 12 h", "Late")):
        z_ = sbt[nm]; put(f"Ben{tag}N", f"{z_['n']:,}".replace(",", "{,}"))
        put(f"Ben{tag}Gap", f"{100 * (z_['Predicted remaining'] - z_['Predicted final size']):.1f}")
        put(f"Ben{tag}Fin", f"{100 * z_['Predicted final size']:.1f}"); put(f"Ben{tag}Rem", f"{100 * z_['Predicted remaining']:.1f}")
        put(f"Ben{tag}Conv", f"{100 * z_['Final size minus observed']:.1f}")

if (RES / "benefit.json").exists() and "gap_ci" in J("benefit.json")["display_age_strata_10pct"]["display < 6 h"]:
    sbc = J("benefit.json")["display_age_strata_10pct"]
    for nm, tag in (("display < 6 h", "Early"), ("display >= 12 h", "Late")):
        ci_ = sbc[nm]["gap_ci"]; put(f"Ben{tag}CI", f"$[{max(100 * ci_[0], 0):.1f},{100 * ci_[1]:.1f}]$")
        put(f"Ben{tag}Obs", f"{100 * sbc[nm]['observed_share_median']:.0f}")

with (PAPER / "numbers_v12.tex").open("w", encoding="utf-8") as f:
    f.write("% generated by code/make_numbers_v12.py from results/*.json; do not edit by hand\n")
    for k, val in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{val}}}\n")
with (RES / "ci_summary.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["source", "budget_or_capacity", "quantity", "point_or_mean", "refit_lo", "refit_hi", "share_positive"]); w.writerows(rows)
print(len(macros), "macros")
