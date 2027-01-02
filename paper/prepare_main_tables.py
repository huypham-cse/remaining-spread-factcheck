"""Generate the main paper's Table 1 (table_opportunity.tex) and Table 2 (table_queue.tex) from saved results.

Works in two layouts: inside the working tree (review-copy-v10 next to the project) and inside the
anonymized release (artifact/paper/, with results in artifact/results). No fitting.
Usage: python prepare_main_tables.py [--check]   (--check compares with the existing .tex files)
"""
import hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / 'results' if (HERE.parent / 'results').exists() else \
    Path(os.environ.get('FACTCHECK_ARTIFACT_ROOT', HERE.parents[1] / 'research-project/research-project/artifact')) / 'results'
SRC = {'x': RES / 'x_main.json',
       'conv': RES / 'research-v10/converted-terminal/summary.json',
       'queue': RES / 'research-v6/queue-features/summary.json'}


def f1(v): return f'{100 * v:.1f}'


def bold_best(vals):
    best = max(v for v in vals if v is not None)
    return ['--' if v is None else (r'\textbf{' + f1(v) + '}' if f1(v) == f1(best) else f1(v)) for v in vals]


def opportunity():
    x = json.loads(SRC['x'].read_text())[0]['rules']; c = json.loads(SRC['conv'].read_text())['cells']
    xv = lambda k: x[k]['capture@0.1']['mean'] if k else None
    cv = lambda cell, k: c[cell]['budgets']['0.1']['rules'][k]['point']
    rows = [('Reposts so far $N$', 'size_so_far', 'size_so_far'),
            (r'Predicted final size $\hat V$', 'pred_virality', 'full_terminal'),
            (r'Converted final size $\hat V-N$', 'pred_virality_minus_N', 'converted_terminal'),
            ('Recent reposts', 'velocity', 'velocity'),
            (r'Age + recent reposts $\hat R_2$', None, 'age_velocity'),
            (r'Full remaining forecast $\hat R$', 'pred_remaining', 'full_remaining')]
    cols = [[xv(xk) for _, xk, _ in rows]] + [[cv(cell, rk) for _, _, rk in rows] for cell in ('twitter-matched-false', 'weibo-matched-false')]
    cols = [bold_best(col) for col in cols]
    body = '\n'.join(f'{label} & ' + ' & '.join(col[i] for col in cols) + r'\\' for i, (label, _, _) in enumerate(rows))
    n = [json.loads(SRC['conv'].read_text())['cells'][k]['n_eval'] for k in ('twitter-matched-false', 'weibo-matched-false')]
    oracle = ' & '.join([f1(xv('oracle_virality')), f1(cv('twitter-matched-false', 'oracle_terminal')), f1(cv('weibo-matched-false', 'oracle_terminal'))])
    return ('\\begin{tabular}{@{}lrrr@{}}\n\\toprule\n & X & Twitter & Weibo\\\\\n'
            f'Rule at decision age & 193,938 & {n[0]:,} & {n[1]:,}\\\\\n\\midrule\n' + body +
            '\n\\midrule\n\\multicolumn{4}{@{}l}{\\emph{Diagnostic, uses the future:}}\\\\\n'
            f'Known final size $N(H)$ & {oracle}\\\\\n\\bottomrule\n\\end{{tabular}}\n')


def queue():
    q = json.loads(SRC['queue'].read_text())['cells']
    cell = lambda v, cap, lag: next(d for d in q if d['variant'] == v and abs(d['capacity'] - cap) < 1e-9 and abs(d['lag_h'] - lag) < 1e-9)
    cs = [cell('const', .02, 0), cell('const', .1, 0), cell('const', .1, 7), cell('followers_published', .1, 0)]
    rules = [('Oldest flag first (FIFO)', 'fifo'), (r'FIFO, 6\,h staleness cutoff', 'fifo_stale'), ('Newest flag first', 'newest_flag'),
             ('Random', 'random'), ('Follower count', 'followers'), ('Reposts so far $N$', 'size_so_far'),
             (r'Predicted final size $\hat V$', 'pred_virality'), (r'Converted terminal $\hat V-N$', 'pred_virality_pois_minus_N'),
             ('Decayed-count proxy', 'hawkes'), ('Reposts in last hour', 'velocity'), (r'Last-hour reposts $\times$ time left', 'velocity_horizon'),
             ('HOaRC-style index', 'hoarc'), (r'Age + last-hour reposts $\hat R_2$', 'age_velocity'), (r'Full remaining forecast $\hat R$', 'pred_remaining')]
    vals = [[d['rules'][k]['vs_greedy']['point'] for d in cs] for _, k in rules]
    best = [max(v[j] for v in vals) for j in range(4)]
    out = []
    for (label, k), v in zip(rules, vals):
        cellstr = []
        for j, val in enumerate(v):
            s = f1(val); s = r'\textbf{' + s + '}' if f1(val) == f1(best[j]) else s
            if j == 1:
                lo, hi = cs[1]['rules'][k]['vs_greedy']['conditional_week_range']; s += f' [{f1(lo)}, {f1(hi)}]'
            cellstr.append(s)
        out.append(f'{label} & ' + ' & '.join(cellstr) + r'\\')
    head = ('\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n & \\multicolumn{3}{c}{Constant effect $r=0.461$} & Follower-dependent effect\\\\\n'
            '\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}\n & Capacity 2\\% & Capacity 10\\% & Capacity 10\\% & Capacity 10\\%\\\\\n'
            'Rule (scored at current age) & No lag & No lag [range] & Lag 7\\,h & No lag\\\\\n\\midrule\n')
    return head + '\n'.join(out) + '\n\\midrule\nAligned greedy benchmark & 100 & 100 & 100 & 100\\\\\n\\bottomrule\n\\end{tabular}\n'


def main():
    outputs = {'table_opportunity.tex': opportunity(), 'table_queue.tex': queue()}
    if '--check' in sys.argv:
        for name, text in outputs.items():
            old = (HERE / name).read_text(encoding='utf-8')
            print(name, 'identical' if old == text else 'DIFFERENT')
            if old != text:
                for a, b in zip(old.splitlines(), text.splitlines()):
                    if a != b: print('  old:', a, '\n  new:', b)
        return
    for name, text in outputs.items():
        (HERE / name).write_text(text, encoding='utf-8')
    (HERE / 'main-tables-sources.json').write_text(json.dumps(
        {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in SRC.items()}, indent=2) + '\n')
    print('written')


if __name__ == '__main__':
    main()
