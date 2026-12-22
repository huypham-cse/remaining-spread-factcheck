"""Generate manuscript diagnostics and supplementary tables from aggregate JSON only."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];RES=ROOT/'artifact/results';GEN=ROOT/'manuscript/generated'
e=json.loads((RES/'revision_effects.json').read_text());r=json.loads((RES/'revision_rolling.json').read_text());o=json.loads((RES/'revision_optimal.json').read_text())
assert len(r['months'])==6 and len(o['weeks'])==3 and len(e['refit_split_sensitivity'])==5
pct=lambda x:f'{100*x:.1f}'
ci=lambda xs:'['+', '.join(pct(x) for x in xs)+']'
esc=lambda s:s.replace('_',r'\_').replace('%',r'\%')
def table(name,headers,rows,fmt=None):
    fmt=fmt or 'l'+'r'*(len(headers)-1)
    text=[r'\begin{center}\begin{tabular}{'+fmt+'}',r'\toprule',' & '.join(headers)+r'\\\midrule']
    text+=[' & '.join(map(str,row))+r'\\' for row in rows]
    text += [r'\bottomrule\end{tabular}\end{center}']
    (GEN/name).write_text('\n'.join(text)+'\n')
table('revision_bias.tex',['Correction $b$ (\\%)','Adjusted ratio (\\%)','Block interval (\\%)'],[(pct(x['b']),pct(x['rho']),ci(x['block_interval'])) for x in e['hidden_bias']['grid']])
table('revision_match.tex',['Distance','$K$','Caliper','Retained (\\%)','Ratio (\\%)'],[(x['metric'],x['donors'],'None' if x['max_neighbor_distance_caliper'] is None else x['max_neighbor_distance_caliper'],pct(x['retained_fraction']),pct(x['rho'])) for x in e['matching_variants']])
labels={'log_followers':'Log followers','verified':'Verified author','first_note_hours':'First-note age (hours)',
'log1p_user_following_count':'Log following count','log1p_user_account_age_days':'Log account age',
 'tweet_topic_is_economy':'Economy','tweet_topic_is_health':'Health','tweet_topic_is_politics':'Politics','tweet_topic_is_science':'Science'}
for lag in [0,2,4,8,16]:labels[f'log_reposts_k_minus_{lag}']=f'Log reposts at $k-{lag}$'
table('revision_balance.tex',['Covariate','SMD before','SMD after'],[(labels[x['feature']],f"{x['smd_before']:.3f}",f"{x['smd_after']:.3f}") for x in e['balance']])
for lo,hi in [(2,6),(6,12),(12,24),(24,33.25)]:labels[f'display_age_{lo}_{hi}h']=f'Display age [{lo}, {hi}) h'
for lo,hi in [(0,3),(3,6),(6,12),(12,36)]:labels[f'flag_to_display_{lo}_{hi}h']=f'Flag-to-display [{lo}, {hi}) h'
table('revision_heterogeneity.tex',['Group','$n$','Ratio (\\%)','Conditional interval (\\%)'],[(labels[x['group']],f"{x['n']:,}",pct(x['rho']),ci(x['target_week_fixed_match_interval'])) for x in e['heterogeneity']])
table('revision_dr.tex',['Propensity clip','Clipped (\\%)','Control ESS','Ratio (\\%)'],[(x['clip'],pct(x['fraction_clipped']),f"{x['control_weight_ess']:,.0f}",pct(x['rho'])) for x in e['doubly_robust']['variants']])
table('revision_forecast.tex',['Month','$n$ train','$n$ test','RMSE fixed','RMSE rolling','Spearman rolling'],[(x['month'],f"{x['n_train']:,}",f"{x['n_eval']:,}",f"{x['forecast']['fixed']['rmse_log1p']:.3f}",f"{x['forecast']['rolling']['rmse_log1p']:.3f}",f"{x['forecast']['rolling']['spearman_remaining']:.3f}") for x in r['months']])
table('revision_monthly_queue.tex',['Month','Fixed $\\hat R$','Rolling $\\hat R$','$\\hat V$','$\\hat V_P-N$','Velocity','HOaRC','Hawkes'],[(x['month'],pct(x['queue']['fixed']['pred_remaining']))+tuple(pct(x['queue']['rolling'][name]) for name in ['pred_remaining','pred_virality','pred_virality_pois_minus_N','velocity','hoarc','hawkes']) for x in r['months']])
table('revision_optimal.tex',['Week starting','$n$ posts','Greedy value','Optimal value','Greedy/opt. (\\%)'],[(x['week_start'],f"{x['n']:,}",f"{x['greedy_value']:,.0f}",f"{x['optimal_value']:,.0f}",f"{100*x['greedy_over_optimal']:.2f}") for x in o['weeks']])
low,high=e['week_block']['percentile_sensitivity_interval'];refs=[x['rho'] for x in e['refit_split_sensitivity']]
queue=[x['queue']['rolling']['pred_remaining'] for x in r['months']]
rmf=[x['forecast']['fixed']['rmse_log1p'] for x in r['months']];rmr=[x['forecast']['rolling']['rmse_log1p'] for x in r['months']]
s=r'''\textbf{Sensitivity and robustness.} Define unmeasured-confounding bias by $\overline R^{0}_{\rm true}=(1-b)\overline R^{0}$, with $b<1$. The adjusted reduction ratio is
\begin{equation}\label{eq:bias}
\theta(b)=1-\frac{1-\hat\theta}{1-b},\qquad
\hat\theta=1-\frac{\sum_i R_i}{\sum_i R_i^0}.
\end{equation}
This is an assumed outcome-bias function~\cite{vanderweele2011bias}, not a bound on treatment-assignment odds. A refreshed fit gives POINT\% (legacy fit: \res{e-rho}\%); its creation-week sensitivity interval is LOW--HIGH\%, holding forecasts and matches fixed while retaining donor reuse. The point estimate reaches zero at a POINT\% downward correction to the estimated counterfactual mean. An adversarial post-specific correction of BOUND\% can erase the much smaller remaining-spread versus velocity contrast (supplement). Five complete training/donor resplits give REFLO--REFHI\%; donor-count, caliper, and distance variants give MATCHLO--MATCHHI\%. A cross-fitted augmented ATT gives DR\%~\cite{moodie2018att}, under a constructed pseudo-age control design. These checks do not remove confounding. Residual absolute SMD is 0.212 for politics and 0.137 for science; language and pre-display rating histories are unavailable. Ratios differ across topics (43.8--53.1\%) and display-age bands (36.8--53.7\%).

\textbf{Temporal and benchmark checks.} Six monthly expanding-window fits use only complete 36-hour outcomes before each origin. On never-displayed posts, rolling $\hat R$ reaches QLO--QHI\% of the greedy benchmark, with monthly errors and rankings in the supplement. Refitting does not consistently improve on frozen forecasts. Queues restart for each monthly cohort, so this checks temporal stability on observed untreated paths, not the main imputed-path population. On three weekly subsets, an integral hindsight-optimal assignment gives greedy/optimal ratios of OPTLO--OPTHI\%; this does not establish optimality in general.
'''
vals={'POINT':pct(e['reconstructed_rho']),'LOW':pct(low),'HIGH':pct(high),'BOUND':pct(e['hidden_bias']['remaining_vs_velocity']['adversarial_relative_bias_tipping']),
 'REFLO':pct(min(refs)),'REFHI':pct(max(refs)),'MATCHLO':pct(min(x['rho'] for x in e['matching_variants'])),'MATCHHI':pct(max(x['rho'] for x in e['matching_variants'])),
 'DR':pct(e['doubly_robust']['variants'][0]['rho']),'QLO':pct(min(queue)),'QHI':pct(max(queue)),
 'OPTLO':f"{100*min(x['greedy_over_optimal'] for x in o['weeks']):.2f}",'OPTHI':f"{100*max(x['greedy_over_optimal'] for x in o['weeks']):.2f}"}
for k,v in vals.items():s=s.replace(k,v)
(GEN/'revision_summary.tex').write_text(s)
macros='\n'.join(r'\newcommand{\Rev'+k.title()+'}{'+v+'}' for k,v in vals.items())+'\n'
(GEN/'revision_numbers.tex').write_text(macros)
print('Generated revision tables and summary.')
