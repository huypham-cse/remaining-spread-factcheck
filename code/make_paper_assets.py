"""Turn results/*.json into everything the manuscript displays: number macros, two tables
and one figure, written to manuscript/generated/. No number in the paper is typed by hand."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paperfig import apply_style, BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET, GRAY

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
GEN = os.path.join(HERE, "..", "..", "manuscript", "generated")
os.makedirs(GEN, exist_ok=True)
L = lambda f: json.load(open(os.path.join(RES, f)))
M = {}  # macro key -> string

RULE_KEYS = {"random": "rand", "size_so_far": "size", "followers": "fol", "oracle_virality": "ovir", "observed_final_size": "ovir",
             "pred_virality": "pvir", "velocity": "vel", "pred_remaining": "prem", "oracle_remaining": "orem",
             "pred_remaining_x_rho": "premrho", "kappa_times_remaining": "krem", "pred_virality_minus_N": "pvirN"}
MET_KEYS = {"capture@0.05": "c05", "capture@0.1": "c10", "capture@0.2": "c20", "autoc_ratio": "autoc"}
pct = lambda x: f"{100 * x:.1f}"


def put_block(tag, r):
    for rule, d in r["rules"].items():
        for m, mk in MET_KEYS.items():
            if m in d:
                k = f"{tag}-{RULE_KEYS[rule]}-{mk}"
                M[k] = pct(d[m]["mean"]); M[k + "-ci"] = f"[{pct(d[m]['lo'])}, {pct(d[m]['hi'])}]"
    for name, d in r.get("paired", {}).items():
        ab, m = name.split(":")
        a, b = ab.split("-")
        k = f"{tag}-d-{RULE_KEYS[a]}-{RULE_KEYS[b]}-{MET_KEYS[m]}"
        M[k] = f"{100 * d['mean']:+.1f}".replace("+", ""); M[k + "-ci"] = f"[{100 * d['lo']:.1f}, {100 * d['hi']:.1f}]"
    for name, d in r.get("desc", {}).items():
        short = {"inversion_rate_V_vs_R": "invV", "inversion_rate_N_vs_R": "invN", "inversion_all_pairs_V_vs_R": "invVall", "inversion_all_pairs_N_vs_R": "invNall", "share_spread_remaining": "remshare",
                 "share_cascades_dead": "dead", "top10pct_share_of_remaining": "top10", "thm3_inversion_pred": "invpred",
                 "thm3_capture_pred@0.1": "ceil10", "corr_log1pV_log1pR": "corr"}.get(name)
        if short:
            M[f"{tag}-{short}"] = f"{d['mean']:.2f}" if short == "corr" else pct(d["mean"])


def main():
    xm = {r["part"]: r for r in L("x_main.json")}
    A, B, A2 = xm["A_untreated_semi_synthetic"], xm["B_treated_observed"], xm["A_untreated_delay_dependent_rho"]
    put_block("XA", A); put_block("XB", B); put_block("XR", A2)
    put_block("XI", L("x_iid.json")[0])
    put_block("XL", L("x_matched_all.json")[0])
    h24 = {r["part"]: r for r in L("x_h24.json")}
    put_block("XH", h24["A_untreated_semi_synthetic"]); put_block("XHB", h24["B_treated_observed"])
    for r in L("x_scaled.json"):
        put_block("XS" + str(r["value"]).replace(".", "").rstrip("0"), r)  # XS025, XS05, XS2
    fixed = L("x_fixed.json")
    for r in fixed:
        put_block(f"XF{int(r['value'])}", r)
    tw = {(r["clock"], r["subset"]): r for r in L("semi_twitter_main.json")}
    wb = {(r["clock"], r["subset"]): r for r in L("semi_weibo_main.json")}
    for nm, d in [("TW", tw), ("WB", wb)]:
        for (clock, sub), r in d.items():
            put_block(f"{nm}{clock[0]}{sub[0]}", r)  # e.g. TWmf = Twitter, matched clock, false-labelled
    # share of all remaining reposts held by the 10% of posts each rule selects (observed quantity)
    for tag, r in [("XA", A), ("XB", B)]:
        for rule in r["rules"]:
            M[f"{tag}-{RULE_KEYS[rule]}-held10"] = pct(r["rules"][rule]["capture@0.1"]["mean"] * r["desc"]["top10pct_share_of_remaining"]["mean"])
    # data facts
    px, cn, ds = L("prep_x_stats.json"), L("cn_delays.json"), L("descriptives.json")
    M["XB-spearman"] = f"{ds['x_spearman_delay_first_hour']:.2f}"
    for g_, t_ in [("untreated", "gu"), ("treated", "gt")]:
        d_ = ds["x_groups"][g_]
        M[f"{t_}-fol"] = f"{d_['median_followers'] / 1000:.0f}"; M[f"{t_}-ver"] = pct(d_["share_verified"])
        M[f"{t_}-first"] = f"{d_['median_first_hour_reposts']:.0f}"; M[f"{t_}-v36"] = f"{d_['median_reposts_36h']:.0f}"
    ptw, pwb = L("prep_twitter_stats.json"), L("prep_weibo_stats.json")
    f = lambda n: f"{n:,}".replace(",", "{,}")
    M.update({"n-untreated": f(px["untreated"]), "n-treated": f(px["treated"]), "n-treated-win": f(B["n"]), "n-release": f(px["posts_in_release"]),
              "x-delay-median": f"{px['treated_delay_hours']['0.5']:.1f}", "x-delay-mean": f"{px['treated_delay_hours']['mean']:.1f}",
              "x-delay-before-hl": pct(px["treated_share_delay_within_5p75h"]), "x-delay-within36": pct(px["treated_share_delay_within_36h"]), "x-delay-late": pct(1 - px["treated_share_delay_within_36h"]),
              "x-halflife": f"{px['untreated_pooled_half_life_36h_hours']:.2f}",
              "cn-posts": f(cn["posts_with_helpful_note"]), "cn-median": f"{cn['delay_hours_quantiles']['0.5']:.1f}",
              "cn-median-2026": f"{cn['median_hours_by_post_year']['2026']:.1f}", "cn-median-2024": f"{cn['median_hours_by_post_year']['2024']:.1f}",
              "cn-within-hl": pct(cn["share_within_hours"]["5.75"]),
              "tw-n": f(ptw["unique_cascades"]), "tw-false": f(ptw["label_counts"]["false"]), "tw-events": f(ptw["events"]),
              "wb-n": f(pwb["unique_cascades"]), "wb-false": f(pwb["label_counts"]["false"]), "wb-events": f(pwb["events"]),
              "tw-halflife-min": f"{ds['twitter']['false']['half_life_36h_pooled_min']:.0f}", "wb-halflife-h": f"{ds['weibo']['false']['half_life_36h_pooled_min'] / 60:.1f}",
              "tw-scale": f"{ds['twitter']['false']['matched_scale']:.2f}", "wb-scale": f"{ds['weibo']['false']['matched_scale']:.2f}",
              "tw-horizon-h": f"{36 * ds['twitter']['false']['matched_scale']:.1f}", "wb-horizon-h": f"{36 * ds['weibo']['false']['matched_scale']:.1f}",
              "tw-dups": f(ptw["duplicate_user_events_dropped"]), "wb-dups": f(pwb["duplicate_user_events_dropped"])})
    # simulations and theory checks
    sim = L("sim_families.json")
    for r in sim:
        if r["delay_ratio"] == 3.0 and abs(r["rho"] - 0.461) < 1e-9:
            t = {"hawkes_exp": "SE", "hawkes_pl": "SP", "ic_graph": "SI"}[r["family"]]
            M[f"{t}-lemma"] = f"{r['lemma_ratio_overall']:.2f}"
            M[f"{t}-naive-min"] = f"{min(b['naive_ratio_rhoR'] for b in r['lemma_ratio_by_m']):.2f}"
            M[f"{t}-naive-max"] = f"{max(b['naive_ratio_rhoR'] for b in r['lemma_ratio_by_m']):.2f}"
            M[f"{t}-inv"] = pct(r["inversion_rate_V_vs_Delta"])
            M[f"{t}-remshare"] = pct(r["share_spread_remaining"])
            for rule, d in r["rules"].items():
                M[f"{t}-{RULE_KEYS[rule]}-c10"] = pct(d["capture@0.1"]); M[f"{t}-{RULE_KEYS[rule]}-c10-ci"] = f"[{pct(d['lo'])}, {pct(d['hi'])}]"
    lem_all = [b["ratio"] for r in sim if r["family"] != "ic_graph" for b in r["lemma_ratio_by_m"]]
    M["sim-lemma-min"], M["sim-lemma-max"] = f"{min(lem_all):.2f}", f"{max(lem_all):.2f}"
    ic_all = [r["lemma_ratio_overall"] for r in sim if r["family"] == "ic_graph"]
    M["sim-ic-min"], M["sim-ic-max"] = f"{min(ic_all):.2f}", f"{max(ic_all):.2f}"
    M["sim-krem-gap"] = f"{100 * max(abs(r['rules']['kappa_times_remaining']['capture@0.1'] - r['rules']['oracle_remaining']['capture@0.1']) for r in sim):.1f}"
    th = L("theory_check.json")
    M["thm-maxerr"] = f"{max(abs(r[f'capture_theory@{q}'] - r[f'capture_mc@{q}']) for r in th['thm3'] for q in [0.05, 0.1, 0.2]):.3f}"
    M["prop-taustar"] = f"{th['prop2']['tau_star']:.2f}"
    M["prop-maxrelerr"] = pct(max(abs(g[k]["sim_uplift"] / g[k]["theory_uplift"] - 1) for g in th["prop2"]["grid"] for k in "ij"))


    # ---------------- estimated note effects ----------------
    E = L("x_effects.json")
    en, ep, enp, epp = E["noted_biascorr"], E["placebo_biascorr"], E["noted_plain"], E["placebo_plain"]
    ER = {"random": "rand", "followers": "fol", "size_so_far": "size", "pred_virality": "pvir", "pred_virality_pois_minus_N": "pvirp",
          "velocity": "vel", "pred_remaining": "prem"}
    ci2 = lambda c: f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]"
    fi = lambda x: f"{x:,.0f}".replace(",", "{,}").replace("-", "$-$")
    M.update({"e-n": f(E["n_noted_used"]), "e-rho": pct(en["rho_hat"]), "e-rho-ci": ci2(en["rho_hat_ci"]),
              "e-rho-plain": pct(enp["rho_hat"]), "ep-rho": pct(ep["rho_hat"]), "ep-rho-ci": ci2(ep["rho_hat_ci"]),
              "ep-rho-plain": pct(epp["rho_hat"]), "e-pre": f"{100 * (E['pretrend_ratio_noted'] - 1):.1f}",
              "ep-pre": f"{100 * (E['pretrend_ratio_placebo'] - 1):.1f}", "e-display-median": f"{E['median_display_hours']:.1f}",
              "e-flag-display": f"{E['median_flag_to_display_hours']:.1f}"})
    dec = en["deciles"]["pred_remaining"]
    M["e-dec-min5"], M["e-dec-max5"] = pct(min(d["rho"] for d in dec[:5])), pct(max(d["rho"] for d in dec[:5]))
    totR0 = sum(d["mean_R0"] for d in dec)
    M["e-top5-share"] = pct(sum(d["mean_R0"] for d in dec[:5]) / totR0)
    M["e-top7-share"] = pct(sum(d["mean_R0"] for d in dec[:7]) / totR0)
    for tag, blk in [("e", en), ("ep", ep)]:
        for rule, rk in ER.items():
            for q, qk in [(0.05, "q05"), (0.1, "q10"), (0.2, "q20")]:
                c = blk["capture"][f"{rule}@{q}"]
                M[f"{tag}-{rk}-{qk}"] = fi(c["averted_per_post"]); M[f"{tag}-{rk}-{qk}-ci"] = f"[{fi(c['lo'])}, {fi(c['hi'])}]"
        for name, d in blk["paired"].items():
            ab, q = name.split("@")
            if q != "0.1":
                continue
            a_, b_ = ab.split("-")
            M[f"{tag}-d-{ER[a_]}-{ER[b_]}"] = fi(d["mean"]); M[f"{tag}-d-{ER[a_]}-{ER[b_]}-ci"] = f"[{fi(d['lo'])}, {fi(d['hi'])}]"
        for name, d in blk["strat"].items():
            sp, st = name.split("|")
            M[f"{tag}-s-{ER[sp]}|{ER[st]}"] = fi(d["mean"]); M[f"{tag}-s-{ER[sp]}|{ER[st]}-ci"] = f"[{fi(d['lo'])}, {fi(d['hi'])}]"
    M["ep-s-maxabs"] = fi(max(abs(d["mean"]) for d in ep["strat"].values()))
    erows = [("Random", "random"), ("Follower count", "followers"), ("Reposts so far $N$", "size_so_far"), ("Predicted final size $\\hat V$", "pred_virality"),
             ("Count-scale $\\hat V-N$", "pred_virality_pois_minus_N"), ("Reposts in last hour", "velocity"), ("Predicted remaining $\\hat R$", "pred_remaining")]
    bestq = {q: max((r for _, r in erows), key=lambda r: en["capture"][f"{r}@{q}"]["averted_per_post"]) for q in (0.05, 0.1, 0.2)}
    with open(os.path.join(GEN, "tab_effects.tex"), "w") as fh:
        fh.write("\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{Noted posts, top $q$} & Placebo\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}\n"
                 "Rule at display age & 5\\% & 10\\% [95\\% CI] & 20\\% & 10\\% [95\\% CI]\\\\\n\\midrule\n")
        for name, r in erows:
            v = []
            for q in (0.05, 0.1, 0.2):
                c = en["capture"][f"{r}@{q}"]; t = fi(c["averted_per_post"])
                t = f"\\textbf{{{t}}}" if bestq[q] == r else t
                if q == 0.1:
                    t += f" [{fi(c['lo'])}, {fi(c['hi'])}]"
                v.append(t)
            c = ep["capture"][f"{r}@0.1"]
            v.append(f"{fi(c['averted_per_post'])} [{fi(c['lo'])}, {fi(c['hi'])}]")
            fh.write(f"{name} & " + " & ".join(v) + "\\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

    # ---------------- queue replay ----------------
    Q = L("x_queue.json")
    qi = Q["info"]
    M.update({"q-train": f(qi["n_train_posts"]), "q-posts": f(qi["n_queue_posts"]), "q-noted": f(qi["n_noted_in_queue"]),
              "q-flag-median": f"{qi['flag_hours_median']:.1f}", "q-after-flag": pct(qi["share_spread_after_flag"]),
              "q-cap-cal": f"{100 * qi['cap_calibrated']:.0f}", "q-lag-cal": f"{qi['lag_calibrated_h']:.0f}",
              "q-gamma": str(qi["tuning"]["gamma"]), "q-beta": f"{qi['tuning']['beta']:g}"})
    QK = {"const": "c", "followers_published": "f", "followers_stress": "s"}
    QR = {"fifo": "fifo", "fifo_stale": "fifostale", "newest_flag": "newest", "greedy_oracle": "greedy", "hawkes": "hawkes", "hoarc": "hoarc",
          "community_notes_observed": "cn", "pred_virality_pois_minus_N": "pvirp", **RULE_KEYS}
    qcells = {}
    for cell in Q["cells"]:
        tag = f"Q{QK[cell['variant']]}{int(round(cell['capacity'] * 100))}L{int(round(cell['lag_h']))}"
        qcells[(cell["variant"], round(cell["capacity"], 2), int(round(cell["lag_h"])))] = cell
        for rule, d in cell["rules"].items():
            M[f"{tag}-{QR[rule]}"] = pct(d["vs_oracle"]); M[f"{tag}-{QR[rule]}-ci"] = f"[{pct(d['lo'])}, {pct(d['hi'])}]"
            M[f"{tag}-{QR[rule]}-avert"] = pct(d["averted"])
        for name, d in cell["paired"].items():
            if "/" in name:
                a_, b_ = name.split("/")
                M[f"{tag}-r-{QR[a_]}-{QR[b_]}"] = f"{d['mean']:.2f}"; M[f"{tag}-r-{QR[a_]}-{QR[b_]}-ci"] = f"[{d['lo']:.2f}, {d['hi']:.2f}]"
            else:
                a_, b_ = name.split("-")
                M[f"{tag}-d-{QR[a_]}-{QR[b_]}"] = f"{100 * d['mean']:.1f}"; M[f"{tag}-d-{QR[a_]}-{QR[b_]}-ci"] = f"[{100 * d['lo']:.1f}, {100 * d['hi']:.1f}]"
    cap_cal, lag_cal = round(qi["cap_calibrated"], 2), int(round(qi["lag_calibrated_h"]))
    dcn = qi["cn_decomposition"]
    M.update({"q-cn-obs": pct(dcn["cn_observed_averted"]), "q-cn-fixed": pct(dcn["cn_selection_fixed_lag_averted"]),
              "q-cn-late": pct(dcn["cn_share_displayed_after_window"])})
    cols = [(("const", 0.1, 0), "vs"), (("const", 0.1, 0), "av"), (("const", cap_cal, lag_cal), "av"), (("followers_published", 0.1, 0), "vs"), (("followers_stress", 0.1, 0), "vs")]
    qrows = [("Oldest flag first (FIFO)", "fifo"), ("FIFO, 6\\,h staleness cutoff", "fifo_stale"), ("Newest flag first", "newest_flag"), ("Random", "random"),
             ("Follower count", "followers"), ("Reposts so far $N$", "size_so_far"), ("Predicted final size $\\hat V$", "pred_virality"),
             ("Count-scale $\\hat V-N$", "pred_virality_pois_minus_N"), ("Hawkes intensity $\\hat\\lambda$", "hawkes"), ("Reposts in last hour", "velocity"),
             (f"HOaRC-style ($\\gamma={qi['tuning']['gamma']}$)", "hoarc"), ("Predicted remaining $\\hat R$", "pred_remaining"),
             ("$\\hat R$ times true $\\rho_i$ (not feasible)", "pred_remaining_x_rho")]
    feasible = [r for _, r in qrows if r != "pred_remaining_x_rho"]
    with open(os.path.join(GEN, "tab_queue.tex"), "w") as fh:
        fh.write("\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{Constant effect $\\rho=0.461$} & \\multicolumn{2}{c}{Effect varies with followers}\\\\\n"
                 "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n & \\multicolumn{2}{c}{Capacity 10\\%, no lag} & " + f"{100 * cap_cal:.0f}\\%, lag {lag_cal}\\,h" + " & \\multicolumn{2}{c}{Capacity 10\\%, no lag}\\\\\n"
                 "Rule (scored at current age) & \\% of oracle [95\\% CI] & Averted & Averted & Published & Stress\\\\\n\\midrule\n")
        for name, r in qrows:
            vals = []
            for (key, kind) in cols:
                cell = qcells[key]
                d = cell["rules"][r]
                if kind == "av":
                    t = pct(d["averted"])
                    best = max(feasible, key=lambda q: cell["rules"][q]["averted"])
                else:
                    t = pct(d["vs_oracle"])
                    best = max(feasible, key=lambda q: cell["rules"][q]["vs_oracle"])
                if r == best:
                    t = f"\\textbf{{{t}}}"
                if key == ("const", 0.1, 0) and kind == "vs":
                    t += f" [{pct(d['lo'])}, {pct(d['hi'])}]"
                vals.append(t)
            fh.write(f"{name} & " + " & ".join(vals) + "\\\\\n")
        cn = qcells[("const", cap_cal, lag_cal)]["rules"]["community_notes_observed"]
        g = qcells[("const", 0.1, 0)]["rules"]["greedy_oracle"]
        fh.write("\\midrule\nCommunity Notes as observed & -- & -- & " + pct(cn["averted"]) + " & -- & --\\\\\n")
        fh.write("Greedy oracle & 100 & " + pct(g["averted"]) + " & " + pct(qcells[("const", cap_cal, lag_cal)]["rules"]["greedy_oracle"]["averted"]) + " & 100 & 100\\\\\n\\bottomrule\n\\end{tabular}\n")
    feas_all = [r for r in feasible]
    best_cells = [(c["variant"], c["capacity"], c["lag_h"], max(feas_all, key=lambda q: c["rules"][q]["vs_oracle"])) for c in Q["cells"]]
    notbest = [(v, cp, lg, b) for v, cp, lg, b in best_cells if b != "pred_remaining"]
    M["q-ncells"] = str(len(best_cells)); M["q-prem-best"] = str(len(best_cells) - len(notbest))
    M["q-notbest-maxgap"] = f"{100 * max([qcells[(v, round(cp, 2), int(round(lg)))]['rules'][b]['vs_oracle'] - qcells[(v, round(cp, 2), int(round(lg)))]['rules']['pred_remaining']['vs_oracle'] for v, cp, lg, b in notbest] + [0]):.1f}"
    M["q-notbest-rules"] = ", ".join(sorted({ {"hawkes": "the Hawkes intensity", "hoarc": "the HOaRC-style index", "velocity": "last-hour reposts", "pred_virality_pois_minus_N": "the count-scale forecast"}.get(b, b) for *_, b in notbest})) or "none"
    M["q-untreated-prem"] = pct(Q["untreated_only"]["pred_remaining"]); M["q-untreated-pvir"] = pct(Q["untreated_only"]["pred_virality"])
    xf = {int(r["value"]): r for r in fixed}
    for h, r in xf.items():
        M[f"XF{h}-gap"] = f"{100 * (r['rules']['pred_remaining']['capture@0.1']['mean'] - r['rules']['pred_virality']['capture@0.1']['mean']):.1f}"

    # Figure: (a) estimated effect share by decile of R-hat, (b) queue value against capacity
    apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(3.35, 2.0), gridspec_kw={"wspace": 0.45})
    from matplotlib.ticker import NullLocator
    nd = 7
    for blk, lab, col, mk, off in [(en, "Noted posts", BLUE, "o", -0.12), (ep, "Placebo", GRAY, "s", 0.12)]:
        d = blk["deciles"]["pred_remaining"][:nd]
        y = [100 * x["rho"] for x in d]
        lo = [100 * (x["rho"] - x["rho_ci"][0]) for x in d]; hi = [100 * (x["rho_ci"][1] - x["rho"]) for x in d]
        ax[0].errorbar(np.arange(1, nd + 1) + off, y, yerr=[lo, hi], color=col, marker=mk, ls="none", capsize=1.5, elinewidth=0.7, label=lab)
    ax[0].axhline(46.1, color=ORANGE, lw=0.8, ls="--")
    ax[0].text(nd + 0.4, 57, "46.1% (Slaughter et al.)", color=ORANGE, fontsize=5.8, ha="right", va="bottom")
    ax[0].axhline(0, color=GRAY, lw=0.5)
    ax[0].set_xticks(range(1, nd + 1)); ax[0].set_xlabel("Decile of $\\hat R$ (1 = largest)"); ax[0].set_ylabel("Reposts averted (%)")
    ax[0].set_ylim(-30, 105); ax[0].grid(True, axis="y"); ax[0].set_title("(a) Estimated effect", loc="left")
    ax[0].legend(loc="upper right", handlelength=1.0, borderaxespad=0.1, fontsize=5.8, labelspacing=0.25)
    caps = sorted({c["capacity"] for c in Q["cells"] if c["variant"] == "const" and c["lag_h"] == 0})
    styles = [("size_so_far", "Size so far", ORANGE, "s", "--"), ("pred_virality", "Pred. final size", YELLOW, "^", "-."),
              ("velocity", "Last hour", AQUA, "D", "-"), ("pred_remaining", "Pred. remaining", BLUE, "o", "-")]
    for rule, lab, col, mk, ls in styles:
        ax[1].plot([100 * c for c in caps], [100 * qcells[("const", round(c, 2), 0)]["rules"][rule]["vs_oracle"] for c in caps], color=col, marker=mk, ls=ls, label=lab)
    ax[1].set_xscale("log"); ax[1].xaxis.set_minor_locator(NullLocator()); ax[1].set_xticks([2, 5, 10, 20, 50]); ax[1].set_xticklabels(["2", "5", "10", "20", "50"])
    ax[1].set_xlabel("Capacity (%)"); ax[1].set_ylabel("% of greedy oracle"); ax[1].set_ylim(20, 102); ax[1].grid(True)
    ax[1].set_yticks([20, 40, 60, 80, 100])
    ax[1].set_title("(b) Queue replay", loc="left")
    # legend in the empty band below every curve (all values are above 50)
    hd, lb = ax[1].get_legend_handles_labels()
    ax[1].legend(hd[::-1], lb[::-1], loc="lower right", handlelength=1.6, borderaxespad=0.2, fontsize=5.8, labelspacing=0.25)
    fig.savefig(os.path.join(GEN, "fig_main.pdf"))
    # log-normal approximation (Proposition 3) against the measured capture of ranking by true final size
    allp = [("X", r["desc"]["thm3_capture_pred@0.1"]["mean"], r["rules"]["oracle_virality"]["capture@0.1"]["mean"]) for r in fixed]
    allp += [("X", r["desc"]["thm3_capture_pred@0.1"]["mean"], r["rules"][k]["capture@0.1"]["mean"]) for r, k in
             [(A, "oracle_virality"), (B, "observed_final_size"), (L("x_iid.json")[0], "oracle_virality"), (L("x_matched_all.json")[0], "oracle_virality"),
              (h24["A_untreated_semi_synthetic"], "oracle_virality"), (h24["B_treated_observed"], "observed_final_size")] + [(r, "oracle_virality") for r in L("x_scaled.json")]]
    allp += [("O", r["desc"]["thm3_capture_pred@0.1"]["mean"], r["rules"]["oracle_virality"]["capture@0.1"]["mean"]) for r in list(tw.values()) + list(wb.values())]
    err = [(lab, b_ - a_) for lab, a_, b_ in allp]
    xe = [e for lab, e in err if lab == "X"]; oe = [e for lab, e in err if lab == "O"]
    M.update({"ceil-n": str(len(err)), "ceil-x-n": str(len(xe)), "ceil-x-within3": str(sum(abs(e) <= 0.03 for e in xe)),
              "ceil-x-maxover": pct(max(xe)), "ceil-x-maxunder": pct(-min(xe)), "ceil-other-min": pct(min(oe)), "ceil-other-max": pct(max(oe)),
              "ceil-above": str(sum(e > 0 for _, e in err))})
    with open(os.path.join(GEN, "numbers.tex"), "w") as fh:
        fh.write("% generated by artifact/code/make_paper_assets.py -- do not edit\n")
        fh.write("\\newcommand{\\res}[1]{\\csname res@#1\\endcsname}\n")
        for k in sorted(M):
            fh.write(f"\\expandafter\\def\\csname res@{k}\\endcsname{{{M[k]}}}\n")
    print(len(M), "macros written")


if __name__ == "__main__":
    main()
