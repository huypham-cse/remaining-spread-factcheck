"""Write paper/supp_v12.tex (Supplementary S10) from the v12 result files. No fitting."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"; PAPER = HERE.parent / "paper"
from common import ART
J = lambda n: json.loads((RES / n).read_text())
cr, xr, ck, xs, qv, qr = (J(n) for n in ("cascade_refit.json", "x_refit.json", "cascade_clocks.json", "x_strong.json", "queue_variants.json", "queue_refit.json"))
f = lambda x: f"{100 * x:.2f}"
iv = lambda c: f"[{100 * c[0]:.2f}, {100 * c[1]:.2f}]"
L = []
w = L.append

w(r"\section{Additional analyses}")
w(r"Scripts and result files for this section are in the artifact's \nolinkurl{submission/} folder. Hyperparameters are those of the main text unless stated. Seeds are recorded in each result file.")

# S10.1 refit intervals
w(r"\subsection{Intervals that refit every model}")
w(r"Each replicate resamples cascades (Twitter, Weibo; %d replicates) or never-displayed posts (X; %d replicates) with replacement, draws one new decision age per item from the main design, assigns cross-fitting folds by \emph{original} identity so that bootstrap copies never straddle train and test, refits the remaining, terminal and two-input models, and evaluates the false subsets (rumour) or all posts (X) at the stated budget. Queue replicates (%d) resample the pre-2024 training posts by calendar week, refit all four models and pair the 2024 replay with an independent resample of queue weeks. Entries are replicate means with 2.5th--97.5th percentiles; ``share'' is the fraction of replicates above zero. Where the conversion gain nearly closes the target gap (queue, 10\%% capacity), the residual's refit distribution is right-skewed and the unresampled point (%.2f) falls just below its 2.5th percentile; we read that residual as small, not as precisely estimated." % (cr["n_boot"], xr["n_boot"], qr["n_boot"], 100 * qr["caps"]["0.1"]["residual"]["point"]))
w(r"\begin{center}\small\begin{tabular}{@{}llrrrr@{}}\toprule")
w(r"Source & Budget & Target gap & Feature gap & $J(\hat R_2)-J(\hat V)$ & Conversion\\\midrule")
for nm, lab in (("twitter", "Twitter"), ("weibo", "Weibo")):
    for q in ("0.05", "0.1", "0.2"):
        m = cr["sources"][nm]["measures"]["remaining"][q]
        w(f"{lab} & {float(q):.0%} & {f(m['target_gap']['mean'])} {iv(m['target_gap']['ci95'])} & {f(m['feature_gap']['mean'])} {iv(m['feature_gap']['ci95'])} & {f(m['contrast']['mean'])} {iv(m['contrast']['ci95'])} & {f(m['conversion']['mean'])} {iv(m['conversion']['ci95'])}\\\\".replace("%", r"\%"))
for q in ("0.02", "0.05", "0.1", "0.2"):
    m = xr["measures"]["remaining"][q]
    w(f"X & {float(q):.0%} & {f(m['target_gap']['mean'])} {iv(m['target_gap']['ci95'])} & {f(m['feature_gap']['mean'])} {iv(m['feature_gap']['ci95'])} & {f(m['contrast']['mean'])} {iv(m['contrast']['ci95'])} & {f(m['conversion']['mean'])} {iv(m['conversion']['ci95'])}\\\\".replace("%", r"\%"))
for cap in ("0.02", "0.1"):
    c = qr["caps"][cap]
    w(f"Queue & {float(cap):.0%} cap. & {f(c['target_gap']['point'])} {iv(c['target_gap']['ci95'])} & {f(c['feature_gap']['point'])} {iv(c['feature_gap']['ci95'])} & {f(c['contrast']['point'])} {iv(c['contrast']['ci95'])} & {f(c['conversion']['point'])} {iv(c['conversion']['ci95'])}\\\\".replace("%", r"\%"))
w(r"\bottomrule\end{tabular}\end{center}")
w(r"Because every replicate refits the models and redraws ages, these intervals include training and decision-age variability that the conditional ranges of S2--S3 hold fixed. At the primary 10\% budget they are nonetheless narrower than the conditional ranges of the direct two-input-versus-terminal contrast in S2 ($[-2.42,29.35]$ and $[0.49,25.27]$), and exclude zero for both the target gap and that contrast. Queue entries are seed-0 point estimates with refit intervals.")

# S10.2 clocks
w(r"\subsection{Decision-age and clock sensitivity}")
w(r"C0 re-runs the main design with new seeds and draws (S2 reports the original run; the two differ by Monte Carlo variation in age draws and folds). C1 calibrates the matched clock with the half-life of \emph{all} cascades (label-free). C2 uses the raw 36-hour clock. C4 draws ages uniformly on $[0,H/2]$. C3 places each cascade's age at a fixed fraction $f$ of its own time to half its final size; this uses the future to place ages (never as an input) and is a mechanism check, not a deployable design. Means over %d age draws at a 10\%% budget; ``T$>$F'' is the share of draws with a larger target than feature gap." % ck["n_draws"])
w(r"\begin{center}\small\begin{tabular}{@{}llrrrrrr@{}}\toprule")
w(r"& & \multicolumn{3}{c}{False subset} & \multicolumn{3}{c}{All cascades}\\\cmidrule(lr){3-5}\cmidrule(lr){6-8}")
w(r"Source & Design & Target & Feature & T$>$F & Target & Feature & T$>$F\\\midrule")
names = {"C0": "C0 matched (main design, re-run)", "C1": "C1 all-cascade clock", "C2": "C2 raw clock", "C4": "C4 uniform ages", "C3_0.25": "C3, $f=0.25$", "C3_0.5": "C3, $f=0.5$", "C3_1.0": "C3, $f=1$"}
for nm, lab in (("twitter", "Twitter"), ("weibo", "Weibo")):
    for c in ("C0", "C1", "C2", "C4", "C3_0.25", "C3_0.5", "C3_1.0"):
        a = ck["sources"][nm][c]["false"]["0.1"]; b = ck["sources"][nm][c]["all"]["0.1"]
        w(f"{lab} & {names[c]} & {f(a['target_gap']['mean'])} & {f(a['feature_gap']['mean'])} & {100 * a['share_target_gt_feature']:.0f}\\% & {f(b['target_gap']['mean'])} & {f(b['feature_gap']['mean'])} & {100 * b['share_target_gt_feature']:.0f}\\%\\\\")
w(r"\bottomrule\end{tabular}\end{center}")
w(r"Under every realistic clock (C0, C1, C2, C4) the target gap exceeds the feature gap in at least 95\% of draws. Under C3, remaining spread is close to a constant fraction of final size, so ranking by either target is nearly equivalent and the target gap disappears; at $f=1$ the age itself reveals each cascade's time scale, which inflates the value of the age input. The target gap therefore measures how unevenly review times fall across cascade life cycles.")

# S10.3 alternative measures
w(r"\subsection{Alternative value measures}")
w(r"The refit replicates of S10.1 (and, for the queue, the seed-0 models) are re-scored, without further refitting, by remaining reposts discounted with a 6- or 12-hour half-life (on the source's clock), by reposts in the next 6 hours only, and by top-decile precision against true remaining spread. Queue entries replay seed-0 models under the corresponding credit and greedy benchmark. Values at a 10\% budget or capacity.")
w(r"\begin{center}\small\begin{tabular}{@{}llrrrrr@{}}\toprule")
w(r"Measure & Source & $\hat R$ & $\hat V$ & $\hat R_2$ & Target gap & Feature gap\\\midrule")
lab = {"remaining": "Remaining (main)", "disc6": "Discounted, 6 h", "disc12": "Discounted, 12 h", "short6": "Next 6 h"}
for g in ("remaining", "disc6", "disc12", "short6"):
    for nm, sl in (("twitter", "Twitter"), ("weibo", "Weibo"), ("x", "X"), ("queue", "Queue")):
        if nm == "queue":
            z = qv["variants"]["base"][g]["0.1"]; R, V, R2 = z["R"], z["V"], z["R2"]
        else:
            z = (xr["measures"] if nm == "x" else cr["sources"][nm]["measures"])[g]["0.1"]; R, V, R2 = z["R"]["mean"], z["V"]["mean"], z["R2"]["mean"]
        w(f"{lab[g]} & {sl} & {f(R)} & {f(V)} & {f(R2)} & {f(R - V)} & {f(R - R2)}\\\\")
for nm, sl in (("twitter", "Twitter"), ("weibo", "Weibo"), ("x", "X")):
    z = (xr["precision_at_k"] if nm == "x" else cr["sources"][nm]["precision_at_k"])["0.1"]
    w(f"Top-decile precision & {sl} & {f(z['R']['mean'])} & {f(z['V']['mean'])} & {f(z['R2']['mean'])} & {f(z['R']['mean'] - z['V']['mean'])} & {f(z['R']['mean'] - z['R2']['mean'])}\\\\")
w(r"\bottomrule\end{tabular}\end{center}")

# S10.4 stronger learners
w(r"\subsection{Stronger learners and full-history inputs on X}")
w(r"Five decision-age draws on all 193,938 never-displayed posts with shared folds. ``Large'' is gradient boosting with up to 1,000 trees, learning rate .05, 63 leaves, minimum leaf size 20 and early stopping on a 10\% validation split. ``History'' adds 24 inputs: the counts in each of the last 16 bins and cumulative counts at 1, 2, 4, 8, 16, 32, 64 and 128 bins (capped at the decision bin).")
w(r"\begin{center}\small\begin{tabular}{@{}lrr@{}}\toprule Model & 2\% budget & 10\% budget\\\midrule")
for r, l in xs["models"].items():
    w(f"{l} & {f(xs['values']['0.02'][r]['mean'])} & {f(xs['values']['0.1'][r]['mean'])}\\\\")
w(f"Last-hour reposts & {f(xs['values']['0.02']['velocity']['mean'])} & {f(xs['values']['0.1']['velocity']['mean'])}\\\\")
w(r"\bottomrule\end{tabular}\end{center}")

gr = J("x_gru.json")
w(r"\paragraph{Sequence model.} A one-layer GRU (hidden size 32) reads the log-count of reposts in every 15-minute bin up to the decision bin (its output at bin $k$ depends only on bins $\le k$), concatenated with log age, log followers and verification, and predicts log1p remaining reposts (Adam, %d epochs, mean squared error). It shares decision ages and folds with the boosted models it is compared with (%d draws)." % (gr["epochs"], gr["draws"]))
w(r"\begin{center}\small\begin{tabular}{@{}lrrrr@{}}\toprule Budget & GRU, full sequence & Full GBT ($\hat R$) & Two-input GBT ($\hat R_2$) & Last hour\\\midrule")
for q in ("0.02", "0.05", "0.1", "0.2"):
    z = gr["values"][q]; w(f"{float(q):.0%} & {f(z['gru'])} & {f(z['R'])} & {f(z['R2'])} & {f(z['velocity'])}\\\\".replace("%", r"\%"))
w(r"\bottomrule\end{tabular}\end{center}")

# S10.5 queue sensitivity
w(r"\subsection{Queue training-set and input sensitivity}")
w(r"Seed-0 models, constant $r$, no lag; values are \%% of aligned greedy. ``Drop boundary'' retrains without the training posts whose 36-hour outcome windows reach 1 January 2024 (%s training posts remain). ``No author inputs'' removes follower and verification snapshots from the full models. All rows come from the reimplementation; its main-training row is within 0.6 points of the 2\%% and 10\%% columns of the main text's queue table." % f"{qv['variants']['drop_boundary']['n_train_posts']:,}")
w(r"\begin{center}\small\begin{tabular}{@{}llrrrrr@{}}\toprule Variant & Capacity & $\hat R$ & $\hat V$ & $\hat V-N$ & $\hat R_2$ & Last hour\\\midrule")
for v, l in (("base", "Main training"), ("drop_boundary", "Drop boundary"), ("no_author", "No author inputs")):
    for cap in ("0.02", "0.05", "0.1", "0.2"):
        z = qv["variants"][v]["remaining"][cap]
        w(f"{l} & {float(cap):.0%} & {f(z['R'])} & {f(z['V'])} & {f(z['conv'])} & {f(z['R2'])} & {f(z['velocity'])}\\\\".replace("%", r"\%"))
w(r"\bottomrule\end{tabular}\end{center}")

qi = J("queue_imputation.json")
w(r"\paragraph{Imputed post-display paths.} The 12.1\%% of queue posts with an imputed suffix use estimated no-note paths. We rebuild these paths with the original matching code, changing only the donor count (10, 20, 40; regression-corrected totals), dropping the correction (raw donor-mean totals) or using one random donor. Queue models are unchanged because they train on never-displayed posts. The $K=20$ rebuild reproduces the archived paths (largest absolute difference %.2f reposts)." % qi["k20_reproduction_max_abs_diff"])
w(r"\begin{center}\small\begin{tabular}{@{}llrrrrr@{}}\toprule Paths & Capacity & $\hat R$ & $\hat V$ & $\hat V-N$ & $\hat R_2$ & Last hour\\\midrule")
for v, l in (("corrected_K10", "Corrected, $K=10$"), ("corrected_K20", "Corrected, $K=20$ (main)"), ("corrected_K40", "Corrected, $K=40$"), ("raw_total_K20", "Raw donor totals, $K=20$"), ("single_K20", "Single donor")):
    for cap in ("0.02", "0.1"):
        z = qi["variants"][v][cap]
        w(f"{l} & {float(cap):.0%} & {f(z['R'])} & {f(z['V'])} & {f(z['conv'])} & {f(z['R2'])} & {f(z['velocity'])}\\\\".replace("%", r"\%"))
w(r"\bottomrule\end{tabular}\end{center}")

# S10.6 when subtraction suffices
cd = J("conversion_diagnostic.json"); ca = J("cascade_refit_all.json")
w(r"\subsection{When does subtracting observed reposts suffice?}")
w(r"Since $\hat V-N=R+(\hat V-V)$, the converted score ranks by remaining spread plus the terminal forecast's error. We summarize that error relative to what remains by the median of $|\hat V-V|/\max(R,1)$ on held-out outcomes (cross-fitted for the cascade sources and X; for the queue, cross-fitted on pre-2024 training posts only, so no 2024 outcome is used). The conversion share is the conversion gain divided by the target gap at a 10\% budget or capacity, taken from refit-replicate means (queue: unresampled refit point); on the small false subsets these differ from the shares over 40 delay draws (Twitter 48\% there, Weibo 25\%) because refits also resample cascades, but the ordering below does not change.")
w(r"\begin{center}\small\begin{tabular}{@{}lrr@{}}\toprule Setting & Error-to-remaining & Conversion share of target gap\\\midrule")
lab = {"queue": "Queue (10\\%, refit point)", "x": "X (never displayed)", "twitter-all": "Twitter, all cascades", "twitter-false": "Twitter, false", "weibo-false": "Weibo, false", "weibo-all": "Weibo, all cascades"}
for k in sorted(cd["settings"], key=lambda k: cd["settings"][k]["error_to_remaining"]):
    z = cd["settings"][k]; w(f"{lab[k]} & {z['error_to_remaining']:.2f} & {100 * z['conversion_share']:.0f}\\%\\\\")
w(r"\bottomrule\end{tabular}\end{center}")
w(r"Across the %d non-overlapping settings (X, queue, all Twitter, all Weibo; the false subsets are nested in the latter two) the Spearman correlation is %.2f, a descriptive pattern on few settings: the criterion was formulated after inspecting them, so we offer it as a heuristic rather than a validated threshold. Neither the share of spread still to come at review nor the tail weight of final sizes explains the pattern (X is as heavy-tailed as Weibo yet converts well); the relevant quantity is the forecast's absolute error at the scale of the remaining spread, which a practitioner can measure on historical outcomes before choosing between subtraction and retraining." % (len(cd["spearman_settings"]), cd["spearman"]))
if (RES / "diag_synth.json").exists():
    ds = J("diag_synth.json")
    zs = {"i.i.d.": ds}; zs.update({lab_: J(f"diag_synth_{st_}.json") for st_, lab_ in (("remaining", "Unseen part"), ("agescaled", "Age-scaled"), ("shrink", "Shrinkage"))})
    w(r"\emph{Controlled test.} To test the heuristic away from the settings that suggested it, we inject known errors into terminal forecasts at matched decision ages on X, all Twitter and all Weibo cascades, under four error structures with $z\sim\mathcal N(0,1)$ and $\sigma\in\{%s\}$ (3 draws each): i.i.d.\ $\hat V=V e^{\sigma z}$; error only on the unseen part, $\hat V=N+R e^{\sigma z}$; error shrinking as the cascade completes, $\hat V=V e^{\sigma z\sqrt{R/V}}$; and regression-style shrinkage, $\log(1+\hat V)=0.7\log(1+V)+0.3\,\overline{\log(1+V)}+\sigma z$. Each is scored at 2, 5, 10 and 20\%% budgets (%d cells per structure). Recovery is the share of the terminal forecast's shortfall to the oracle that subtraction closes, $(J(\hat V-N)-J(\hat V))/(1-J(\hat V))$; entries are medians by ratio bin (--: no cells)." % (", ".join(f"{s:g}" for s in ds["sigmas"]), len(ds["cells"])))
    w(r"\begin{center}\small\begin{tabular}{@{}lrrrr@{}}\toprule Error-to-remaining & " + " & ".join(zs) + r"\\\midrule")
    for k_ in ds["by_ratio_bin"]:
        a_, b_ = k_.split("-"); lab_ = f"{a_}--{b_}" if b_ != "inf" else f"$\\geq$ {a_}"
        w(lab_ + " & " + " & ".join("--" if z["by_ratio_bin"][k_]["median_recovery"] is None else f"${100 * z['by_ratio_bin'][k_]['median_recovery']:.0f}$\\%" for z in zs.values()) + "\\\\")
    w(r"Spearman & " + " & ".join(f"${z['spearman_all']:.2f}$" for z in zs.values()) + r"\\\bottomrule\end{tabular}\end{center}")
    w(r"Below a ratio of 0.25 subtraction closes at least 96\% of the shortfall under every structure; above 1 it closes at most 18\%. Between them recovery depends on how the error is structured: errors confined to the unseen part hurt sooner than i.i.d.\ or age-scaled errors. Shrinkage toward the mean, the typical failure of a log-target learner on large cascades, puts every cell above 1, where subtraction fails as the rule predicts (its within-structure correlation is therefore uninformative). The observed forecasts fall in the middle band (queue 0.50, X 0.52, Twitter 0.62; subtraction recovers most of the gap) and above 1 (Weibo 1.20; it recovers none). A practical rule: subtract when the historical ratio is below about 0.25, retrain when it reaches 1, and in between compare both on historical outcomes.")
if (RES / "observed_forecasts.json").exists():
    ofc = J("observed_forecasts.json"); t10 = sorted([c for c in ofc["cells"] if c["budget"] == 0.1], key=lambda c: c["ratio"])
    labs = {"x-all": "X, all", "x-1-6h": "X, 1--6 h", "x-6h+": "X, $\\geq$6 h", "twitter-false": "Twitter, false", "twitter-all": "Twitter, all", "weibo-false": "Weibo, false", "weibo-all": "Weibo, all"}
    w(r"\emph{Real forecasts.} The injected errors are synthetic. As an out-of-sample check on forecasts not used to formulate the rule, we score four real final-size forecasts (gradient boosting on log targets with the full or the two-input features, gradient boosting with a Poisson loss on raw counts, and the SEISMIC-style final popularity) on X (all posts and the 1--6 h and $\geq$6 h review strata, each normalized by its own oracle; one age draw), and on Twitter and Weibo (false and all cascades; %d age draws, averaged), with the same ratio and recovery as above at a 10\%% budget. Spearman correlation across the %d cells: $%.2f$." % (ofc["draws"], len(t10), ofc["spearman_10pct"]))
    w(r"\begin{center}\small\begin{tabular}{@{}llrr@{}}\toprule Setting & Forecast & Ratio & Recovery\\\midrule")
    for c in t10:
        w(f"{labs[c['setting']]} & {c['forecast']} & {c['ratio']:.2f} & ${100 * c['recovery']:.0f}$\\%\\\\")
    w(r"\bottomrule\end{tabular}\end{center}")
    w(r"No real forecast reaches a ratio below 0.5, so the lower end of the rule is supported only by injected errors. Above 1, no real forecast recovers more than a quarter of its shortfall, confirming the retrain end. Between 0.5 and 1 recovery varies widely (it is lowest in the 1--6 h stratum, where few reposts have yet been observed), so the ratio there warns rather than decides.")
w(r"Evaluating all cascades instead of the false subsets raises the selected count at a 10\%% budget from 58 to 214 (Twitter) and from 231 to 466 (Weibo). Refit intervals (%d replicates, matched clock):" % ca["n_boot"])
w(r"\begin{center}\small\begin{tabular}{@{}lrrrrr@{}}\toprule Source & Target gap & Feature gap & $J(\hat R_2)-J(\hat V)$ & Conversion & Residual\\\midrule")
for nm, l in (("twitter", "Twitter, all"), ("weibo", "Weibo, all")):
    z = ca["sources"][nm]["0.1"]
    w(f"{l} & " + " & ".join(f"{f(z[k]['mean'])} {iv(z[k]['ci95'])}" for k in ("target_gap", "feature_gap", "contrast", "conversion", "residual")) + "\\\\")
w(r"\bottomrule\end{tabular}\end{center}")

# S10.7 point-process baseline, 2x2 design, value of past exposure, decision-age strata
se = J("seismic.json")
w(r"\subsection{A simplified SEISMIC-style predictor, the full $2\times2$ design and the value of past exposure}")
w(r"\emph{SEISMIC-style estimator.} Following SEISMIC (Zhao et al., KDD 2015), infectiousness at the decision age $t$ is $p_t=N(t)/\sum_i\Phi(t-t_i)$ over observed reposts $t_i$, with the power-law memory kernel $\phi(s)=c_0$ for $s\le s_0$ and $c_0(s/s_0)^{-(1+\theta)}$ after ($s_0=5$ minutes on X's clock, rescaled like the horizon; $\theta=0.242$), and expected further first-generation reposts are $p_t\sum_i[\Phi(H-t_i)-\Phi(t-t_i)]$. SEISMIC's published output is final popularity, $N(t)$ plus expected further reposts as $H\to\infty$. Per-repost follower counts are not available, so every repost has unit exposure and the branching correction is dropped; the estimator needs no training and no target choice. \emph{Two-input terminal model} $\hat V_2$ completes the target-by-input design. \emph{Value of past exposure:} rules are re-scored with value $R+\alpha N(t)$, where $\alpha$ is the worth of an already-made repost relative to a future one. Means over %d (Twitter/Weibo) and %d (X) decision-age draws at a 10\%% budget." % (se["draws"]["cascades"], se["draws"]["x"]))
w(r"\begin{center}\small\begin{tabular}{@{}lrrrrrrr@{}}\toprule Setting & $\hat R$ & $\hat V$ & $\hat R_2$ & $\hat V_2$ & SEISMIC remaining & SEISMIC final & Last hour\\\midrule")
for (src, sub), l in ((("twitter", "false"), "Twitter, false"), (("twitter", "all"), "Twitter, all"), (("weibo", "false"), "Weibo, false"), (("weibo", "all"), "Weibo, all"), (("x", "all"), "X")):
    z = se["sources"][src][sub]["0.1"]
    w(f"{l} & {f(z['R'])} & {f(z['V'])} & {f(z['R2'])} & {f(z['V2'])} & {f(z['seismic'])} & {f(z['seismic_final'])} & {f(z['velocity'])}\\\\")
w(r"\bottomrule\end{tabular}\end{center}")
w(r"The target change matters within the point-process estimator itself: ranking by its final-popularity output instead of its own expected remaining spread costs 11--20 points. Truncating the final output at the value horizon $H$ instead of $H\to\infty$ changes these values by at most 0.2 points, so the gap is not a horizon mismatch. It also matters at both input levels: $\hat R_2-\hat V_2$ is positive in every setting. A terminal model with only two inputs beats the ten-input terminal model, because richer inputs let it reproduce the observed prefix that the terminal target rewards.")
w(r"\begin{center}\small\begin{tabular}{@{}l" + "r" * len(se["sources"]["x"]["all"]["alpha"]) + r"@{}}\toprule $\alpha$ & " + " & ".join(se["sources"]["x"]["all"]["alpha"]) + r"\\\midrule")
for (src, sub), l in ((("twitter", "false"), "Twitter, false"), (("weibo", "false"), "Weibo, false"), (("x", "all"), "X")):
    al = se["sources"][src][sub]["alpha"]
    w(f"{l}: $\\hat R-\\hat V$ & " + " & ".join(f"{100 * (al[a]['R'] - al[a]['V']):.1f}" for a in al) + "\\\\")
w(r"\bottomrule\end{tabular}\end{center}")
st = se["x_age_strata"]
w(r"Final-size ranking overtakes remaining-spread ranking only when an already-made repost is worth roughly a fifth to a quarter of a future one. \emph{Decision-age strata on X} (10\%% budget within stratum): for reviews at 1--6 hours (mean %.0f posts per draw) the target gap is %.2f points and the feature gap %.2f; at 6 hours or later (mean %.0f posts per draw) they are %.2f and %.2f. No X review age falls below one hour under the empirical delay distribution. The gap grows with review age, as expected when more of the final size has already been observed." % (st["1-6h"]["n"], 100 * (st["1-6h"]["R"] - st["1-6h"]["V"]), 100 * (st["1-6h"]["R"] - st["1-6h"]["R2"]), st[">=6h"]["n"], 100 * (st[">=6h"]["R"] - st[">=6h"]["V"]), 100 * (st[">=6h"]["R"] - st[">=6h"]["R2"])))

# S10.8 target-specific tuning (X) and observed-path queue
if (RES / "x_tuned.json").exists() and (RES / "queue_observed.json").exists():
    xt = J("x_tuned.json"); qo = J("queue_observed.json")
    w(r"\subsection{Tuning, temporal validation, observed-path queues, loss and decaying effects}")
    w(r"\emph{Tuning.} On X, each model is tuned for its own target over %d settings (leaves 15--127, learning rate .03--.15, minimum leaf 20--200, up to 1,000 trees with early stopping), selected by validation error on an inner 80/20 split of training rows, then cross-fitted (%d draws). Values at a 10\%% budget: $\hat R$ %s, $\hat V$ %s, $\hat R_2$ %s, $\hat V_2$ %s, $\hat V-N$ %s, last hour %s; target gap %s and feature gap %s points." % (
        xt["grid_size"], xt["draws"], f(xt["values"]["0.1"]["R"]), f(xt["values"]["0.1"]["V"]), f(xt["values"]["0.1"]["R2"]), f(xt["values"]["0.1"]["V2"]), f(xt["values"]["0.1"]["conv"]), f(xt["values"]["0.1"]["velocity"]),
        f(xt["values"]["0.1"]["R"] - xt["values"]["0.1"]["V"]), f(xt["values"]["0.1"]["R"] - xt["values"]["0.1"]["R2"])))
    w(r"\emph{Observed-path queue.} Replaying only the %s queue posts with fully observed paths (including first display at or after 36 hours), with the same seed-0 models:" % f"{qo['n_posts']:,}")
    w(r"\begin{center}\small\begin{tabular}{@{}lrrrrr@{}}\toprule Capacity & $\hat R$ & $\hat V$ & $\hat V-N$ & $\hat R_2$ & Last hour\\\midrule")
    for cap in ("0.02", "0.05", "0.1", "0.2"):
        z = qo[cap]; w(f"{float(cap):.0%} & {f(z['R'])} & {f(z['V'])} & {f(z['conv'])} & {f(z['R2'])} & {f(z['velocity'])}\\\\".replace("%", r"\%"))
    w(r"\bottomrule\end{tabular}\end{center}")
if (RES / "queue_decay.json").exists():
    qd = J("queue_decay.json")
    w(r"\emph{Note effect decaying with post age.} If a displayed note's effect halves every 6, 12 or 24 hours of post age at service (credit $=$ remaining spread $\times 0.5^{\text{age}/h}$; aligned greedy uses the same credit), seed-0 queue values are:")
    w(r"\begin{center}\small\begin{tabular}{@{}llrrrrr@{}}\toprule Half-life & Capacity & $\hat R$ & $\hat V$ & $\hat V-N$ & $\hat R_2$ & Last hour\\\midrule")
    for h in ("6h", "12h", "24h"):
        for cap in ("0.02", "0.1"):
            z = qd[f"effect_half_life_{h}"][cap]
            w(f"{h[:-1]} h & {float(cap):.0%} & {f(z['R'])} & {f(z['V'])} & {f(z['conv'])} & {f(z['R2'])} & {f(z['velocity'])}\\\\".replace("%", r"\%"))
    w(r"\bottomrule\end{tabular}\end{center}")
    w(r"Decaying effects widen the target gap (late service of a large post is worth less) and leave the feature gap small at 10\% capacity; at 2\% capacity last-hour reposts beat the full model for 6- and 12-hour half-lives and trail it by 0.7 points for 24 hours, reinforcing that tight capacity favours the raw signal.")
if (RES / "x_temporal.json").exists():
    xp = J("x_temporal.json"); v = xp["values"]["0.1"]; g = xp["per_split_gaps"]["0.1"]
    w(r"\emph{Temporal validation.} Instead of shuffled cross-fitting, X posts are cut into creation-time quintiles; for each of the last four, all models are trained on earlier quintiles only (%d age draws, %d splits). Values at a 10\%% budget: $\hat R$ %s, $\hat V$ %s, $\hat R_2$ %s, $\hat V-N$ %s, last hour %s; target gap %s (smallest split %s) and feature gap %s points." % (
        xp["draws"], len(g["target_gap"]), f(v["R"]), f(v["V"]), f(v["R2"]), f(v["conv"]), f(v["velocity"]), f(v["R"] - v["V"]), f(min(g["target_gap"])), f(v["R"] - v["R2"])))
if (RES / "queue_r2loss.json").exists():
    ql = J("queue_r2loss.json")["remaining"]
    w(r"\emph{Loss of the two-input queue model.} Refitting the two-input remaining model with a Poisson loss on raw counts (other rules unchanged, seed 0) gives, at 2/5/10/20\%% capacity, %s." % ", ".join(f(ql[c]["R2"]) for c in ("0.02", "0.05", "0.1", "0.2")) +
      r" Last-hour reposts reach %s at the same capacities." % ", ".join(f(ql[c]["velocity"]) for c in ("0.02", "0.05", "0.1", "0.2")))

if (RES / "benefit.json").exists():
    bj = J("benefit.json"); B = bj["budgets"]; rules = list(B["0.1"]["rules"])
    LAB = {"Final size minus observed": "Final size minus observed (same forecast)", "Poisson final size minus observed": "Final size minus observed (Poisson-loss forecast)",
           "Counterfactual remaining (oracle-free)": "True no-note remaining spread (infeasible)"}
    w(r"\subsection{Value measured by estimated note benefit}")
    w(r"Every result above scores rules by remaining reposts, an assumed value. Here value is the benefit actually estimated for a displayed note. We take the %s X posts whose note was displayed within 36 hours and review each at its actual display time (median %.1f hours). A post's benefit is the reposts its note is estimated to have averted, $(c_H-c_k)-(N_H-N_k)$, where $c$ is the no-note counterfactual path (mean increment of 20 matched never-displayed donors, rescaled to a cross-fitted regression-corrected total, as for the queue's imputed paths in Section 3) and $N$ the observed path. Notes averted %.0f\%% of counterfactual remaining reposts in total. Ranking models are trained only on never-displayed posts at sampled ages ($%d$ draws, scores averaged), so no treated outcome enters training, and the counterfactual correction is fitted independently of them. Entries are the share of the largest averted total obtainable at each budget; the last row ranks by the counterfactual remaining spread itself, an infeasible ceiling that shows how well remaining spread tracks benefit." % (f"{bj['n_posts']:,}", bj["median_display_h"], 100 * bj["averted_share"], bj["draws"]))
    w(r"\begin{center}\small\begin{tabular}{@{}lrrrrr@{}}\toprule Rule & 2\% & 5\% & 10\% & 20\% & Averted/post (10\%)\\\midrule")
    for r in rules:
        w(f"{LAB.get(r, r)} & " + " & ".join(f"{100 * B[q]['rules'][r]['oracle_share']:.1f}" for q in ("0.02", "0.05", "0.1", "0.2")) + f" & {B['0.1']['rules'][r]['averted_per_post']:,.0f}\\\\")
    w(r"\bottomrule\end{tabular}\end{center}")
    if "display_age_strata_10pct" in bj:
        sb = bj["display_age_strata_10pct"]
        w(r"\emph{By display time} (10\% budget within each group; interval: 300 post resamples, fixed scores; refit intervals are in S10.10):")
        w(r"\begin{center}\small\begin{tabular}{@{}lrrrrrr@{}}\toprule Note shown & Posts & Observed share & $\hat R$ & $\hat V$ & $\hat V-N$ & $\hat R-\hat V$\\\midrule")
        for nm, lab in (("display < 6 h", "$<$6 h"), ("display 6-12 h", "6--12 h"), ("display >= 12 h", "$\\geq$12 h")):
            z = sb[nm]
            w(f"{lab} & {z['n']:,} & {100 * z['observed_share_median']:.0f}\\% & {100 * z['Predicted remaining']:.1f} & {100 * z['Predicted final size']:.1f} & {100 * z['Final size minus observed']:.1f} & $[{100 * z['gap_ci'][0]:.1f}, {100 * z['gap_ci'][1]:.1f}]$\\\\")
        w(r"\bottomrule\end{tabular}\end{center}")
        w(r"Observed share: median of reposts received by the display time over the counterfactual 36-hour total.")
    iv_ = B["0.1"]["intervals"]
    w(r"At 10\%%, %d post resamples with fixed scores give: predicted remaining minus predicted final size $[%.1f, %.1f]$ points; final size minus observed reposts minus predicted final size $[%.1f, %.1f]$; predicted remaining minus last-hour reposts $[%.1f, %.1f]$. The benefit estimate inherits the matching assumptions of the counterfactual. In the archived estimator run, untreated posts given pseudo display ages show an overall effect of $-1.3$\%% $[-3.7, 0.8]$ and a remaining-minus-final-size contrast of 10 $[-14, 33]$ averted reposts per checked post at 10\%%, against 359 $[315, 404]$ for noted posts, so the contrast is not produced by the estimator; its placebo slope across forecast deciles ($-1.26$ points per decile, $[-2.70, 0.09]$) shows it is not neutral to fine effect heterogeneity. We therefore use this measure to check the direction and size of the main answers, not as a causal effect of ranking." % (bj["n_boot"], *[100 * x for x in iv_["remaining_minus_final"]], *[100 * x for x in iv_["converted_minus_final"]], *[100 * x for x in iv_["remaining_minus_last_hour"]]))

alts = [(p_, J(f"benefit_{p_}.json")) for p_ in ("cf_cum_plain", "cf_cum_single") if (RES / f"benefit_{p_}.json").exists()]
if alts:
    w(r"\emph{Counterfactual choice.} Because the corrected counterfactual is itself a remaining-spread estimate, we repeat the check with counterfactual paths that share less with the ranking models: plain donor means without regression correction, and one random donor per post. Values at 10\% (predicted remaining / predicted final size / final size minus observed / two inputs / last hour / counterfactual-remaining ceiling):")
    for p_, bq in alts:
        rr = bq["budgets"]["0.1"]["rules"]; iv2 = bq["budgets"]["0.1"]["intervals"]["remaining_minus_final"]
        w(r"%s: %s; remaining minus final size $[%.1f, %.1f]$ (%d post resamples, fixed scores)." % ({"cf_cum_plain": "Plain matching", "cf_cum_single": "Single donor"}[p_],
          " / ".join(f"{100 * rr[r]['oracle_share']:.1f}" for r in ("Predicted remaining", "Predicted final size", "Final size minus observed", "Age + last hour (remaining)", "Last-hour reposts", "Counterfactual remaining (oracle-free)")), 100 * iv2[0], 100 * iv2[1], bq["n_boot"]))
    w(r"With noisier counterfactuals the benefit departs further from remaining spread (the ceiling stays near 84\% while every feasible rule falls), yet the ordering is unchanged: predicted remaining beats predicted final size, subtraction recovers most of the difference, and two inputs match the full model.")

xe_p = ART / "results/rerun-20261011/x_effects.json"
if xe_p.exists():
    xe = json.loads(xe_p.read_text())
    labs6 = [("noted_plain", "Plain donor means"), ("noted_plain_H2", "Plain, donors from the held-out half"), ("noted_scaled", "Scaled donor means"),
             ("noted_biascorr", "Regression-corrected total"), ("noted_biascorr_xfit", "Cross-fitted correction (main)"), ("noted_biascorr_linear", "Linear correction")]
    w(r"\emph{Six counterfactual constructions} (archived estimator run on %s noted posts; plain and scaled use all eligible donors, other rows use held-out donors; averted reposts per checked post at 10\%%, paired post-bootstrap interval with fixed selections and denominator):" % f"{xe['noted_biascorr_xfit']['n']:,}")
    w(r"\begin{center}\small\begin{tabular}{@{}lrr@{}}\toprule Counterfactual & Remaining $-$ final size & Remaining $-$ last hour\\\midrule")
    for k_, l_ in labs6:
        pr = xe[k_]["paired"]; a_ = pr["pred_remaining-pred_virality@0.1"]; b_ = pr["pred_remaining-velocity@0.1"]
        w(f"{l_} & {a_['mean']:.0f} [{a_['lo']:.0f}, {a_['hi']:.0f}] & {b_['mean']:.0f} [{b_['lo']:.0f}, {b_['hi']:.0f}]\\\\")
    w(r"\bottomrule\end{tabular}\end{center}")
    w(r"The target contrast is positive with intervals above zero under every construction; only the small contrast between two aligned rules changes sign under the linear correction.")

(PAPER / "supp_v12.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
print("ok", len(L))
