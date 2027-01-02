"""Generate the v10 supplement decomposition tables from saved results (no fitting).

supp_decomp_cross.tex: all 24 Twitter/Weibo cells (source x clock x subset x budget).
supp_decomp_queue.tex: all 25 queue cells, converted-terminal and paired aligned-rule contrasts.
"""
import hashlib, json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Working tree (review-copy-v10 next to the project) or release layout (artifact/paper/).
ART = HERE.parent / 'results' if (HERE.parent / 'results').exists() else Path(os.environ.get('FACTCHECK_ARTIFACT_ROOT', HERE.parents[1] / 'research-project/research-project/artifact')) / 'results'
CONV = ART / 'research-v10/converted-terminal/summary.json'
QUEUE = ART / 'research-v6/queue-features/summary.json'
conv = json.loads(CONV.read_text()); q = json.loads(QUEUE.read_text())


def p(v): return f'{100 * v:.2f}'


def r(st, d=1):
    lo, hi = st['conditional_mixture_range']
    return f"{100 * st['point']:.2f} [{100 * lo:.{d}f},{100 * hi:.{d}f}]"


rows = []
for src, tag in (('twitter', 'TW'), ('weibo', 'WE')):
    for clock, ck in (('matched', 'M'), ('raw', 'R')):
        for sub in ('false', 'all'):
            cell = conv['cells'][f'{src}-{clock}-{sub}']
            for bq in ('0.05', '0.1', '0.2'):
                b = cell['budgets'][bq]; ru = b['rules']; pa = b['paired']; rw = b['ratio_within_resamples']
                rows.append(' & '.join([tag, ck, sub, str(int(round(float(bq) * 100))),
                    p(ru['full_terminal']['point']), p(ru['converted_terminal']['point']), p(ru['full_remaining']['point']),
                    p(ru['oracle_terminal']['point']), p(pa['oracle_remaining-oracle_terminal']['point']),
                    p(pa['converted_terminal-full_terminal']['point']), r(pa['full_remaining-converted_terminal']),
                    f"{rw['point_ratio_of_mean_gaps']:.1f}", f"{100 * rw['share_resamples_target_gap_gt_feature_gap']:.1f}"]) + r'\\')
cross = (r'''{\footnotesize\setlength{\tabcolsep}{2.6pt}
\begin{longtable}{@{}llllrrrrrrlrr@{}}
\toprule
Data & Clock & Subset & q(\%) & Term. & Conv. & Full R & Known $N(H)$ & Mism. & Conv.\ gain & Residual R$-$Conv. & Ratio & TG$>$FG(\%)\\
\midrule\endhead
''' + '\n'.join(rows) + '\n' + r'''\bottomrule
\end{longtable}}
''')
(HERE / 'supp_decomp_cross.tex').write_text(cross, encoding='utf-8')

names = {'const': 'C', 'followers_published': 'P', 'followers_stress': 'F', 'followers_midrank_stress': 'M'}
qrows = []
for c in q['cells']:
    g = lambda k: 100 * c['rules'][k]['vs_greedy']['point']
    tg = g('pred_remaining') - g('pred_virality'); fg = g('pred_remaining') - g('age_velocity')

    def pr(key):
        f = c['paired'][key]['fraction_of_greedy']; lo, hi = f['conditional_week_range']
        return f"{100 * f['point']:.2f} [{100 * lo:.2f},{100 * hi:.2f}]"
    qrows.append(' & '.join([names[c['variant']], f"{100 * c['capacity']:g}", f"{c['lag_h']:g}",
        f"{g('pred_virality'):.2f}", f"{g('pred_virality_pois_minus_N'):.2f}", f"{g('pred_remaining'):.2f}",
        f"{g('pred_virality_pois_minus_N') - g('pred_virality'):.2f}", f"{g('pred_remaining') - g('pred_virality_pois_minus_N'):.2f}",
        pr('age_velocity-pred_virality_pois_minus_N'), pr('age_velocity-hoarc'), f'{tg / fg:.1f}' if fg >= 0.05 else '--']) + r'\\')
queue = (r'''{\footnotesize\setlength{\tabcolsep}{2.6pt}
\begin{longtable}{@{}lrrrrrrrllr@{}}
\toprule
Effect & Cap.(\%) & Lag(h) & Term. & Conv. & Full R & Conv.\ gain & R$-$Conv. & A+V minus Conv. & A+V minus HOaRC & Ratio\\
\midrule\endhead
''' + '\n'.join(qrows) + '\n' + r'''\bottomrule
\end{longtable}}
''')
(HERE / 'supp_decomp_queue.tex').write_text(queue, encoding='utf-8')
(HERE / 'supp-decomposition-sources.json').write_text(json.dumps(
    {str(pth.relative_to(HERE.parents[1])): hashlib.sha256(pth.read_bytes()).hexdigest() for pth in (CONV, QUEUE)}, indent=2) + '\n')
print(len(rows), len(qrows))

# S2.2: terminal-loss control (P1.6), all 24 cells.
LC_PATH = ART / 'research-v10/terminal-loss-control/summary.json'
lc = json.loads(LC_PATH.read_text()); lrows = []
for src, tag in (('twitter', 'TW'), ('weibo', 'WE')):
    for clock, ck in (('matched', 'M'), ('raw', 'R')):
        for sub in ('false', 'all'):
            cell = lc['cells'][f'{src}-{clock}-{sub}']
            for bq in ('0.05', '0.1', '0.2'):
                b = cell['budgets'][bq]; ru = b['rules']; pa = b['paired']
                lrows.append(' & '.join([tag, ck, sub, str(int(round(float(bq) * 100))),
                    p(ru['converted_terminal']['point']), p(ru['smeared_converted']['point']), p(ru['poisson_converted']['point']),
                    p(ru['full_remaining']['point']), p(ru['poisson_remaining']['point']),
                    r(pa['full_remaining-smeared_converted']), r(pa['full_remaining-poisson_converted']),
                    r(pa['poisson_remaining-poisson_converted'])]) + '\\\\')
(HERE / 'supp_loss_control.tex').write_text(r'''{\footnotesize\setlength{\tabcolsep}{2.4pt}
\begin{longtable}{@{}llllrrrrrlll@{}}
\toprule
Data & Clock & Subset & q(\%) & Conv. & Smear. & Pois.\ conv. & Full R & Pois.\ R & R$-$Smear. & R$-$Pois.\ conv. & Pois.\ R$-$Pois.\ conv.\\
\midrule\endhead
''' + '\n'.join(lrows) + '\n' + r'''\bottomrule
\end{longtable}}
''', encoding='utf-8')
srcs = json.loads((HERE / 'supp-decomposition-sources.json').read_text())
srcs[str(LC_PATH.relative_to(HERE.parents[1]))] = hashlib.sha256(LC_PATH.read_bytes()).hexdigest()
(HERE / 'supp-decomposition-sources.json').write_text(json.dumps(srcs, indent=2) + '\n')
print('loss-control rows', len(lrows))
