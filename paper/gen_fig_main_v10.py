"""v10 Figure 2: (a) target gap split into conversion + residual beside the feature gap;
(b) queue value by capacity including the converted terminal forecast and HOaRC-style index.
Same size, palette and style as the v7/v8 figure. No fitting; reads saved summaries only."""
from pathlib import Path
import hashlib, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
# Working tree or release layout (artifact/paper/).
ART = HERE.parent if (HERE.parent / 'code/paperfig.py').exists() else Path(os.environ.get('FACTCHECK_ARTIFACT_ROOT', HERE.parents[2] / 'research-project/research-project/artifact'))
WS = ART.parent if (HERE.parent / 'code/paperfig.py').exists() else HERE.parents[2]
sys.path.insert(0, str(ART / 'code'))
from paperfig import apply_style, BLUE, ORANGE, AQUA, YELLOW, VIOLET, GRAY

CONV = ART / 'results/research-v10/converted-terminal/summary.json'
QUEUE = ART / 'results/research-v6/queue-features/summary.json'
LIGHT = tuple(.55 + .45 * c for c in matplotlib.colors.to_rgb(BLUE))
GREEN = '#222222'


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    out = HERE / 'fig_main.pdf'
    if out.exists():
        raise RuntimeError('preserve prior output')
    c = json.loads(CONV.read_text()); q = json.loads(QUEUE.read_text())
    apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(3.35, 2.0), gridspec_kw={'wspace': .47})
    ext = {'cross_source': {}, 'queue': {}}
    w = .3
    for i, cell in enumerate(['twitter-matched-false', 'weibo-matched-false']):
        P = c['cells'][cell]['budgets']['0.1']['paired']
        conv = 100 * P['converted_terminal-full_terminal']['point']
        res = 100 * P['full_remaining-converted_terminal']['point']
        tg = P['full_remaining-full_terminal']; fg = P['full_remaining-age_velocity']
        tgp = 100 * tg['point']; tlo, thi = [100 * v for v in tg['conditional_mixture_range']]
        fgp = 100 * fg['point']; flo, fhi = [100 * v for v in fg['conditional_mixture_range']]
        assert abs(conv + res - tgp) < 1e-9
        ax[0].bar(i - w / 2 - .02, conv, w, color=LIGHT, edgecolor=BLUE, lw=.5, label='Conversion' if i == 0 else None)
        ax[0].bar(i - w / 2 - .02, res, w, bottom=conv, color=BLUE, edgecolor=BLUE, lw=.5, label='Residual' if i == 0 else None)
        ax[0].errorbar(i - w / 2 - .02, tgp, yerr=[[tgp - tlo], [thi - tgp]], color='k', capsize=1.5, elinewidth=.6, lw=0)
        ax[0].bar(i + w / 2 + .02, fgp, w, color=VIOLET, edgecolor=VIOLET, lw=.5, label='Features' if i == 0 else None)
        ax[0].errorbar(i + w / 2 + .02, fgp, yerr=[[fgp - flo], [fhi - fgp]], color='k', capsize=1.5, elinewidth=.6, lw=0)
        ext['cross_source'][cell] = {'conversion_pp': conv, 'residual_pp': res, 'target_gap_pp': tgp, 'target_range_pp': [tlo, thi],
                                     'feature_gap_pp': fgp, 'feature_range_pp': [flo, fhi]}
    ax[0].axhline(0, color=GRAY, lw=.6)
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(['Twitter', 'Weibo']); ax[0].set_xlim(-.55, 1.55)
    ax[0].set_ylim(-12, 38); ax[0].set_yticks([-10, 0, 10, 20, 30])
    ax[0].set_ylabel('Gain (oracle points)'); ax[0].set_title('(a) Target or features', loc='left')
    ax[0].grid(True, axis='y'); ax[0].legend(loc='upper right', handlelength=1., borderaxespad=.1, fontsize=5.4, labelspacing=.2)
    cells = sorted([d for d in q['cells'] if d['variant'] == 'const' and d['lag_h'] == 0], key=lambda d: d['capacity'])
    assert len(cells) == 6
    styles = [('size_so_far', 'Size so far', ORANGE, 's', '--'), ('pred_virality', 'Pred. final size', YELLOW, '^', '-.'),
              ('age_velocity', 'Age + velocity', VIOLET, 'v', '--'), ('velocity', 'Last hour', AQUA, 'D', '-'),
              ('hoarc', 'HOaRC-style', GRAY, 'x', ':'), ('pred_virality_pois_minus_N', 'Converted final', GREEN, 'P', '-'),
              ('pred_remaining', 'Pred. remaining', BLUE, 'o', '-')]
    for rule, label, color, mk, ls in styles:
        caps = [100 * d['capacity'] for d in cells]; vals = [100 * d['rules'][rule]['vs_greedy']['point'] for d in cells]
        ax[1].plot(caps, vals, color=color, marker=mk, ls=ls, label=label, ms=2.6)
        ext['queue'][rule] = {'capacity_percent': caps, 'percent_same_cell_aligned_greedy': vals}
    ax[1].set_xscale('log'); ax[1].xaxis.set_minor_locator(NullLocator()); ax[1].set_xticks([2, 5, 10, 20, 50]); ax[1].set_xticklabels(['2', '5', '10', '20', '50'])
    ax[1].set_xlabel('Capacity (%)'); ax[1].set_ylabel('% of aligned greedy'); ax[1].set_ylim(20, 102); ax[1].set_yticks([20, 40, 60, 80, 100]); ax[1].grid(True)
    ax[1].set_title('(b) Queue replay', loc='left')
    hd, lb = ax[1].get_legend_handles_labels()
    ax[1].legend(hd[::-1], lb[::-1], loc='lower right', handlelength=1.6, borderaxespad=.2, fontsize=5.0, labelspacing=.15)
    fig.savefig(out); fig.savefig(HERE / 'fig_main.png', dpi=300); plt.close(fig)
    man = {'scope': 'v10 Figure 2 from saved summaries; no fitting.', 'script_sha256': sha(Path(__file__)),
           'sources': {str(p.relative_to(WS)).replace('\\', '/'): sha(p) for p in (CONV, QUEUE, ART / 'code/paperfig.py')},
           'values': ext, 'pdf_sha256': sha(out)}
    (HERE / 'fig_main-v10-manifest.json').write_text(json.dumps(man, indent=2) + '\n', encoding='utf-8')
    print('ok', man['pdf_sha256'])


if __name__ == '__main__':
    main()
