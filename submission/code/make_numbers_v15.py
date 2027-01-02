"""Macros and Table 1 for the displayed-note evaluation (point estimates: benefit.json, 3 age draws; intervals:
benefit_refit.json, every model refit; temporal hold-out: benefit_temporal.json). Reads saved results only.
Usage: python make_numbers_v15.py"""
import json
from common import RES

PAPER = RES.parent / "paper"
J = lambda n: json.loads((RES / n).read_text())
b, rf, tp = J("benefit.json"), J("benefit_refit.json"), J("benefit_temporal.json")
S = rf["summary"]; out = []
put = lambda k, v: out.append("\\newcommand{\\%s}{%s}" % (k, v))
ci = lambda v, d=1: ("$[%.*f,%.*f]$" % (d, 100 * v[0], d, 100 * v[1])).replace("[-0.0,", "[0.0,").replace("[-0,", "[0,")
name = {"0.02": "Two", "0.05": "Five", "0.1": "Ten", "0.2": "Twenty"}
for q, tag in name.items():
    r = b["budgets"][q]["rules"]; rem, fin = r["Predicted remaining"], r["Predicted final size"]
    put(f"BR{tag}Cost", "%.1f" % (100 * (rem["oracle_share"] - fin["oracle_share"]))); put(f"BR{tag}CostCI", ci(S[q]["reuse_cost"]))
    put(f"BR{tag}Rel", "%.0f" % (100 * (rem["averted_per_post"] / fin["averted_per_post"] - 1))); put(f"BR{tag}RelCI", ci(S[q]["relative_gain_averted"], 0))
    put(f"BR{tag}FeatCI", ci(S[q]["feature_gap"])); put(f"BR{tag}ConvCI", ci(S[q]["conversion_gain"]))
    assert S[q]["share_cost_positive"] == 1.0
r10 = b["budgets"]["0.1"]["rules"]
put("BRRemPP", f"{r10['Predicted remaining']['averted_per_post']:,.0f}".replace(",", "{,}")); put("BRFinPP", f"{r10['Predicted final size']['averted_per_post']:,.0f}".replace(",", "{,}"))
put("BRShareCI", ci(S["0.1"]["recovered_share"], 0)); put("BRNBoot", rf["n_boot"])
for g, tag in zip(S["groups"], ("Early", "Mid", "Late")):
    put(f"BR{tag}CI", ci(g["reuse_cost"])); put(f"BR{tag}FeatCI", ci(g["feature_gap"]))
CONV = "Final size minus observed"; fb = b["display_fine_bins_10pct"]
for g, d, tag in zip(S["fine"], fb, "ABCDEFG"):
    cost = d["Predicted remaining"] - d["Predicted final size"]
    put(f"Fine{tag}Cost", "%.1f" % (100 * cost)); put(f"Fine{tag}CI", ci(g["reuse_cost"]))
    put(f"Fine{tag}Spent", "%.0f" % (100 * d["observed_share_median"])); put(f"Fine{tag}N", f"{d['n']:,}".replace(",", "{,}"))
    put(f"Fine{tag}Ratio", "%.2f" % d["error_to_remaining"]); put(f"Fine{tag}RatioPois", "%.2f" % d["error_to_remaining_poisson"])
    put(f"Fine{tag}Rec", "%.0f" % (100 * (d[CONV] - d["Predicted final size"]) / cost))
    for r, t in (("Predicted remaining", "Rem"), ("Predicted final size", "Fin"), (CONV, "Conv"), ("Poisson final size minus observed", "ConvPois")):
        put(f"Fine{tag}{t}", "%.1f" % (100 * d[r]))
early = [d["error_to_remaining"] for d in fb[:-1]]
put("FineRatioLo", "%.2f" % min(early)); put("FineRatioHi", "%.2f" % max(early))
qs = S["0.1"]["recovered_share_quantiles"]; put("BRShareMin", "%.0f" % (100 * S["0.1"]["recovered_share_min"]))
put("BRSharePoisCI", ci(S["0.1"]["recovered_share_poisson"], 0)); put("BRSharePoisBad", "%.0f" % (100 * S["0.1"]["recovered_share_poisson_below_half"]))
put("BRTwoShareCI", ci(S["0.02"]["recovered_share"], 0))
put("BenTwoConv", "%.1f" % (100 * b["budgets"]["0.02"]["rules"][CONV]["oracle_share"]))
put("BenPoisConv", "%.1f" % (100 * r10["Poisson final size minus observed"]["oracle_share"]))
v = tp["values"]; put("BTN", f"{tp['n_test']:,}".replace(",", "{,}")); put("BTTrainN", f"{tp['n_train']:,}".replace(",", "{,}"))
for k, tag in (("rem", "Rem"), ("fin", "Fin"), ("conv", "Conv"), ("two", "Two")):
    put(f"BT{tag}", "%.1f" % (100 * v["0.1"][k])); put(f"BTLate{tag}", "%.1f" % (100 * v["groups"][2][k]))
put("BTCost", "%.1f" % (100 * (v["0.1"]["rem"] - v["0.1"]["fin"]))); put("BTLateCost", "%.1f" % (100 * (v["groups"][2]["rem"] - v["groups"][2]["fin"])))
for p, tag in (("cf_cum_plain", "Plain"), ("cf_cum_single", "Single")):
    rr = J(f"benefit_{p}.json")["budgets"]["0.1"]["rules"]
    put(f"B{tag}Rem", "%.1f" % (100 * rr["Predicted remaining"]["oracle_share"])); put(f"B{tag}Fin", "%.1f" % (100 * rr["Predicted final size"]["oracle_share"]))
    put(f"B{tag}Rel", "%.0f" % (100 * (rr["Predicted remaining"]["averted_per_post"] / rr["Predicted final size"]["averted_per_post"] - 1)))
    sg = J(f"benefit_{p}.json")["display_age_strata_10pct"]; gap = lambda g: 100 * (sg[g]["Predicted remaining"] - sg[g]["Predicted final size"])
    put(f"B{tag}LateCost", "%.1f" % gap("display >= 12 h"))
    assert max(gap("display < 6 h"), gap("display 6-12 h")) < 0  # no cost before twelve hours under this construction
    fb_ = J(f"benefit_{p}.json")["display_fine_bins_10pct"]
    assert max(d["Predicted remaining"] - d["Predicted final size"] for d in fb_) < 0  # nor inside narrower delay bins
    put(f"Val{tag}LateShare", "%.0f" % (100 * J("benefit_value_check.json")[p]["by_delay"][-1]["averted_share"]))
# existing benchmark checks, values for the robustness table
import re
from decimal import Decimal, ROUND_HALF_UP
xp, xt, qo = J("x_temporal.json")["values"]["0.1"], J("x_tuned.json")["values"]["0.1"], J("queue_observed.json")["0.1"]
for tag, d in (("Temp", xp), ("Tuned", xt), ("ObsQ", qo)):
    put(f"{tag}R", "%.1f" % (100 * d["R"])); put(f"{tag}V", "%.1f" % (100 * d["V"])); put(f"{tag}Gap", "%.1f" % (100 * (d["R"] - d["V"])))
old = "\n".join((PAPER / f).read_text(encoding="utf-8") for f in ("numbers.tex", "decomposition.tex", "numbers_v12.tex")); mac = lambda k: float(re.search(r"\\newcommand\{\\%s\}\{([\d.]+)\}" % k, old).group(1))
put("SeisXGap", "%.1f" % (mac("SeisXRem") - mac("SeisXFin")))
def one(k, bracket=False):
    m = re.search(r"\\newcommand\{\\%s\}\{(.*)\}" % k, old).group(1)
    return "$[%.1f,%.1f]$" % tuple(float(x) for x in re.findall(r"-?[\d.]+", m)) if bracket else str(Decimal(m).quantize(Decimal("0.1"), ROUND_HALF_UP))  # match the two-decimal source tables
for k in ("XFull", "XTerminal", "XTarget", "TwFull", "TwTerminal", "TwTarget", "WbFull", "WbTerminal", "WbTarget", "QFull", "QTerminal", "QTarget", "QConvGain", "XFeature", "QFeature"):
    put(k + "One", one(k))
for k in ("XRefitTarget", "TwRefitTarget", "WbRefitTarget", "QRefitTenTarget", "BenPlainTargetCI", "BenSingleTargetCI", "XRefitFeature", "QRefitTenFeature", "WbAllRefitResid"):
    put(k + "One", one(k, True))
# neural sequence model (GRU) trained on each target
gj = J("x_gru_targets.json"); assert gj["epochs"] == 8, "rerun x_gru_targets.py with 8 epochs"
for tag, d in (("GruBen", gj["bench_remaining_spread"]["0.1"]), ("GruDisp", gj["displayed_averted_reposts"]["0.1"]), ("GruLate", gj["displayed_averted_reposts"]["display >= 12 h"])):
    put(tag + "R", "%.1f" % (100 * d["gru_remaining"])); put(tag + "V", "%.1f" % (100 * d["gru_final"]))
    put(tag + "Gap", "%.1f" % (100 * (d["gru_remaining"] - d["gru_final"]))); put(tag + "Conv", "%.1f" % (100 * d["gru_final_minus_N"]))
# value measure against remaining spread, and the pseudo-display placebo of the archived estimator run
vc = J("benefit_value_check.json")["cf_cum"]; vp = J("benefit_value_check.json")["cf_cum_plain"]
put("ValShareEarly", "%.0f" % (100 * vc["by_delay"][0]["averted_share"])); put("ValShareLate", "%.0f" % (100 * vc["by_delay"][-1]["averted_share"]))
put("ValPlainEarly", "%.0f" % (100 * vp["by_delay"][0]["averted_share"])); put("ValPlainLate", "%.0f" % (100 * vp["by_delay"][-1]["averted_share"]))
put("ValRho", "%.2f" % vc["spearman"]); put("ValOverlap", "%.0f" % (100 * vc["top_decile_overlap"]))
from common import ART
xe = json.loads((ART / "results/rerun-20261011/x_effects.json").read_text())
for tag, key in (("Placebo", "placebo_biascorr_xfit"), ("Noted", "noted_biascorr_xfit")):
    c_ = xe[key]["paired"]["pred_remaining-pred_virality@0.1"]
    put(f"Arch{tag}", "%.0f" % c_["mean"]); put(f"Arch{tag}CI", "$[%.0f,%.0f]$" % (c_["lo"], c_["hi"]))
put("ArchN", f"{xe['n_placebo']:,}".replace(",", "{,}"))
(PAPER / "numbers_v15.tex").write_text("% generated by code/make_numbers_v15.py; do not edit by hand\n" + "\n".join(out) + "\n", encoding="utf-8")

# Table 1: displayed notes only, rules by budget and display delay
st = b["display_age_strata_10pct"]
rows = [("Reposts so far $N$", "Reposts so far"), ("Final-size forecast $\\Vhat$", "Predicted final size"),
        ("\\quad minus observed, $\\Vhat-N$", "Final size minus observed"), ("Last-hour reposts", "Last-hour reposts"),
        ("Remaining, 2 inputs $\\Rtwo$", "Age + last hour (remaining)"), ("Remaining, full inputs $\\Rhat$", "Predicted remaining")]
cols = [[100 * b["budgets"]["0.02"]["rules"][r]["oracle_share"] for _, r in rows], [100 * r10[r]["oracle_share"] for _, r in rows]]
cols += [[100 * st[g][r] for _, r in rows] for g in ("display < 6 h", "display 6-12 h", "display >= 12 h")]
best = [max(c) for c in cols]; orc = "Counterfactual remaining (oracle-free)"
L = [r"\begin{tabular}{@{}lrr@{\hspace{10pt}}rrr@{}}", r"\toprule",
     r" & \multicolumn{2}{c}{All notes} & \multicolumn{3}{c}{10\% budget, note shown}\\\cmidrule(r{8pt}){2-3}\cmidrule{4-6}",
     r"Queue ordered by & 2\% & 10\% & $<$6\,h & 6--12\,h & $\geq$12\,h\\", r"\midrule"]
for i, (lab, _) in enumerate(rows):
    L.append(lab + " & " + " & ".join((r"\textbf{%.1f}" if abs(c[i] - m) < 1e-9 else "%.1f") % c[i] for c, m in zip(cols, best)) + r"\\")
L += [r"\midrule", r"\emph{True no-note remaining} & " + " & ".join("\\emph{%.1f}" % (100 * x) for x in
      [b["budgets"]["0.02"]["rules"][orc]["oracle_share"], r10[orc]["oracle_share"]] + [st[g][orc] for g in ("display < 6 h", "display 6-12 h", "display >= 12 h")]) + r"\\",
      r"Posts & \multicolumn{2}{c}{%s} & %s & %s & %s\\" % tuple(f"{x:,}" for x in (b["n_posts"], st["display < 6 h"]["n"], st["display 6-12 h"]["n"], st["display >= 12 h"]["n"])),
      r"\bottomrule", r"\end{tabular}"]
(PAPER / "table_opportunity.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
# Table: displayed notes by budget, with refit intervals (keeps intervals out of the running text)
QS = ("0.02", "0.05", "0.1", "0.2"); rr = lambda q, r: 100 * b["budgets"][q]["rules"][r]["oracle_share"]
REM, FIN = "Predicted remaining", "Predicted final size"; tci = lambda v: ci(v).replace("$", "")
T = [r"\begin{tabular}{@{}l@{\hspace{5pt}}rrrr@{}}", r"\toprule", r"Review budget & 2\% & 5\% & 10\% & 20\%\\", r"\midrule",
     r"Reuse cost (points) & " + " & ".join("%.1f" % (rr(q, REM) - rr(q, FIN)) for q in QS) + r"\\",
     r"\quad refit interval & " + " & ".join(r"{\footnotesize %s}" % tci(S[q]["reuse_cost"]) for q in QS) + r"\\",
     r"More reposts averted (\%) & " + " & ".join("%.0f" % (100 * (b["budgets"][q]["rules"][REM]["averted_per_post"] / b["budgets"][q]["rules"][FIN]["averted_per_post"] - 1)) for q in QS) + r"\\",
     r"Recovered by $\Vhat-N$ (\%) & " + " & ".join("%.0f" % (100 * (rr(q, CONV) - rr(q, FIN)) / (rr(q, REM) - rr(q, FIN))) for q in QS) + r"\\",
     r"Input gain (points) & " + " & ".join(("%.1f" % (rr(q, REM) - rr(q, "Age + last hour (remaining)"))).replace("-", "$-$") for q in QS) + r"\\",
     r"\bottomrule", r"\end{tabular}"]
(PAPER / "table_budget.tex").write_text("\n".join(T) + "\n", encoding="utf-8")
print("\n".join(out)); print("\n".join(L)); print("\n".join(T))
