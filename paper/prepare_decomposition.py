"""Generate decomposition.tex/json for the v10 main from saved results (no fitting)."""
import hashlib, json, os, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Working tree (review-copy-v10 next to the project) or release layout (artifact/paper/).
ART = HERE.parent / 'results' if (HERE.parent / 'results').exists() else Path(os.environ.get('FACTCHECK_ARTIFACT_ROOT', HERE.parents[1] / 'research-project/research-project/artifact')) / 'results'
SRC = {'conv': ART / 'research-v10/converted-terminal/summary.json',
       'x': ART / 'x_main.json',
       'queue': ART / 'research-v6/queue-features/summary.json'}
conv = json.loads(SRC['conv'].read_text()); x = json.loads(SRC['x'].read_text()); q = json.loads(SRC['queue'].read_text())
M = {}; J = {}


def pct(v): return 100 * v


def put(name, value, fmt='{:.2f}'):
    s = fmt.format(value)
    M[name] = '$' + s + '$' if s.startswith('-') else s; J[name] = value


def rng(name, lo_hi):
    J[name] = lo_hi; M[name] = '$[{:.2f},{:.2f}]$'.format(*[pct(v) for v in lo_hi])


for tag, cell in (('Tw', 'twitter-matched-false'), ('Wb', 'weibo-matched-false')):
    b = conv['cells'][cell]['budgets']['0.1']; r = b['rules']; p = b['paired']
    put(tag + 'Conv', pct(r['converted_terminal']['point']))
    put(tag + 'OracleTerm', pct(r['oracle_terminal']['point']))
    put(tag + 'ConvGain', pct(p['converted_terminal-full_terminal']['point']))
    put(tag + 'Residual', pct(p['full_remaining-converted_terminal']['point']))
    rng(tag + 'ResidualRange', p['full_remaining-converted_terminal']['conditional_mixture_range'])
    put(tag + 'Mismatch', pct(p['oracle_remaining-oracle_terminal']['point']))
    put(tag + 'ShareTargetGtFeature', pct(b['ratio_within_resamples']['share_resamples_target_gap_gt_feature_gap']), '{:.1f}')
    put(tag + 'ShareFeatureLeZero', pct(b['ratio_within_resamples']['share_resamples_feature_gap_le_0']), '{:.0f}')

LC = json.loads((ART / 'research-v10/terminal-loss-control/summary.json').read_text())
SRC['loss_control'] = ART / 'research-v10/terminal-loss-control/summary.json'
for tag, cell in (('Tw', 'twitter-matched-false'), ('Wb', 'weibo-matched-false')):
    pa = LC['cells'][cell]['budgets']['0.1']['paired']
    put(tag + 'ResSmear', pct(pa['full_remaining-smeared_converted']['point']))
    put(tag + 'ResPois', pct(pa['full_remaining-poisson_converted']['point']))
    put(tag + 'PoisTarget', pct(pa['poisson_remaining-poisson_converted']['point']))
    rng(tag + 'PoisTargetRange', pa['poisson_remaining-poisson_converted']['conditional_mixture_range'])
    base = conv['cells'][cell]['budgets']['0.1']['paired']['full_remaining-converted_terminal']['point']
    put(tag + 'ResBest', pct(min(base, pa['full_remaining-smeared_converted']['point'], pa['full_remaining-poisson_converted']['point'])))
cnt = sum(b['paired']['poisson_remaining-poisson_converted']['point'] > 0 and b['paired']['full_remaining-poisson_converted']['point'] > 0
          for c in LC['cells'].values() for b in c['budgets'].values())
put('PoisPositiveCells', cnt, '{:d}')
xr = x[0]['rules']; xv = lambda k: pct(xr[k]['capture@0.1']['mean'])
put('XConv', xv('pred_virality_minus_N')); put('XOracleTerm', xv('oracle_virality'))
put('XConvGain', xv('pred_virality_minus_N') - xv('pred_virality'))
put('XResidual', xv('pred_remaining') - xv('pred_virality_minus_N'))
put('XMismatch', xv('oracle_remaining') - xv('oracle_virality'))

ratios = [c['budgets'][k]['ratio_within_resamples']['point_ratio_of_mean_gaps'] for c in conv['cells'].values() for k in c['budgets']]
assert len(ratios) == 24
put('RatioMin', min(ratios), '{:.1f}'); put('RatioMax', max(ratios), '{:.1f}'); put('RatioMedian', statistics.median(ratios), '{:.1f}')

def qcell(cap, lag=0.0, variant='const'):
    return next(c for c in q['cells'] if c['variant'] == variant and abs(c['capacity'] - cap) < 1e-9 and abs(c['lag_h'] - lag) < 1e-9)
for cap, tag in ((0.02, 'Two'), (0.05, 'Five'), (0.1, 'Ten'), (0.2, 'Twenty')):
    c = qcell(cap); g = lambda k: pct(c['rules'][k]['vs_greedy']['point'])
    tg = g('pred_remaining') - g('pred_virality'); fg = g('pred_remaining') - g('age_velocity')
    put('QRatio' + tag, tg / fg, '{:.1f}')
    if tag == 'Ten':
        put('QConv', g('pred_virality_pois_minus_N')); put('QConvGain', g('pred_virality_pois_minus_N') - g('pred_virality'))
        put('QResidual', g('pred_remaining') - g('pred_virality_pois_minus_N'))
        for key, name in (('age_velocity-pred_virality_pois_minus_N', 'QTwoMinusConv'), ('age_velocity-hoarc', 'QTwoMinusHoarc')):
            f = c['paired'][key]['fraction_of_greedy']; put(name, pct(f['point'])); rng(name + 'Range', f['conditional_week_range'])

tex = ''.join('\\newcommand{\\%s}{%s}\n' % (k, v) for k, v in M.items())
(HERE / 'decomposition.tex').write_text(tex, encoding='utf-8')
J['source_sha256'] = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in SRC.items()}
(HERE / 'decomposition.json').write_text(json.dumps(J, indent=2) + '\n', encoding='utf-8')
print(tex)
