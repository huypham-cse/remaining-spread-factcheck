"""v10 add-on: converted-terminal rule (expm1(terminal forecast) - N) and target-gap decomposition.

No refitting. Reads the saved v6 cross-source per-draw scores, rebuilds the identical paired
bootstrap indices, verifies that the seven original rules reproduce the saved values exactly, and
adds the count-scale converted terminal rule. Writes to a new results namespace only.
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import hashlib, json, time
from pathlib import Path
import numpy as np
from core import Cascades, CFG

ROOT = Path(__file__).resolve().parents[2]
V6 = ROOT / 'artifact/results/research-v6/cross-source'
WORK = ROOT / 'artifact/work/research-v6/cross-source'
OUT = ROOT / 'artifact/results/research-v10/converted-terminal'
BUDGETS = (.05, .1, .2); N_DRAWS = 40; N_BOOT = 200
OLD = ('full_remaining', 'age_velocity', 'full_terminal', 'velocity', 'velocity_horizon', 'size_so_far', 'oracle_terminal')
RULES = OLD + ('converted_terminal', 'oracle_remaining')
PAIRS = (('full_remaining', 'full_terminal'),           # target gap
         ('full_remaining', 'age_velocity'),            # feature gap
         ('age_velocity', 'full_terminal'),             # direct contrast
         ('converted_terminal', 'full_terminal'),       # gain from subtracting N
         ('full_remaining', 'converted_terminal'),      # residual target gap
         ('age_velocity', 'converted_terminal'),
         ('oracle_remaining', 'oracle_terminal'),       # pure objective mismatch
         ('oracle_terminal', 'full_remaining'))


def stream(dataset, clock, draw, tag):
    return np.random.default_rng(np.random.SeedSequence([20261141, dataset, clock, draw, tag]))


def tie_ranks(ids):
    ids = np.asarray(ids).astype(str); o = np.lexsort((np.arange(len(ids)), ids))
    rank = np.empty(len(ids), int); rank[o] = np.arange(len(ids)); return rank


def metrics(scores, gain, ties, indices, rules):
    idx = np.asarray(indices, int); g = np.asarray(gain)[idx]; ranks = np.asarray(ties)[idx]; n = idx.shape[1]
    kk = np.array([max(1, round(q * n)) for q in BUDGETS])
    best = np.cumsum(np.sort(g, axis=1)[:, ::-1], axis=1)[:, kk - 1]
    sums = np.empty((len(idx), len(BUDGETS), len(rules)))
    for j, name in enumerate(rules):
        order = np.lexsort((ranks, -np.asarray(scores[name])[idx]), axis=1)
        cs = np.cumsum(np.take_along_axis(g, order, axis=1), axis=1); sums[:, :, j] = cs[:, kk - 1]
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(best[:, :, None] > 0, sums / best[:, :, None], np.nan)


def stat(point, boot):
    p = np.asarray(point, float); z = np.asarray(boot, float).ravel()
    ok = np.isfinite(z).all() and np.isfinite(p).all()
    return {'point': float(p.mean()), 'conditional_mixture_range': np.percentile(z, [2.5, 97.5]).tolist() if ok else None}


def main():
    if OUT.exists():
        raise RuntimeError('preserve prior run')
    OUT.mkdir(parents=True); t0 = time.monotonic()
    desc = json.loads((ROOT / 'artifact/results/descriptives.json').read_text())
    summary = {'cells': {}, 'reproduced_max_abs_diff': 0.0,
               'scope': 'No refit. converted_terminal = expm1(saved log1p terminal forecast) - observed N. '
                        'Same draws, folds, bootstrap indices and tie rules as v6 cross-source.'}
    for di, name in enumerate(('twitter', 'weibo')):
        base = Cascades(name)
        for ci, clock in enumerate(('matched', 'raw')):
            scale = float(desc[name]['false']['matched_scale']) if clock == 'matched' else 1.
            H = 36 * 60 * scale; C = base.truncated(H); ids_rank = tie_ranks(C.ids)
            subsets = {'false': np.flatnonzero(C.labels == CFG['primary_label']), 'all': np.arange(C.n)}
            acc = {s: {'pv': [], 'bv': []} for s in subsets}
            for d in range(N_DRAWS):
                z = np.load(WORK / f'{name}-{clock}' / f'draw-{d:02d}.npz')
                scores = {r: z['score_' + r] for r in OLD}
                y = z['remaining']
                scores['converted_terminal'] = np.expm1(scores['full_terminal']) - scores['size_so_far']
                scores['oracle_remaining'] = y.astype(float)
                brng = stream(di, ci, d, 1)
                for s, ix in subsets.items():
                    sv = {r: v[ix] for r, v in scores.items()}; sy = y[ix]; tie = ids_rank[ix]
                    pv = metrics(sv, sy, tie, np.arange(len(ix))[None, :], RULES)[0]
                    bi = brng.integers(0, len(ix), (N_BOOT, len(ix)))
                    bv = np.concatenate([metrics(sv, sy, tie, bi[k:k + 25], RULES) for k in range(0, N_BOOT, 25)])
                    diff = max(np.nanmax(np.abs(pv[:, :len(OLD)] - z['point_value_' + s])),
                               np.nanmax(np.abs(bv[:, :, :len(OLD)] - z['boot_value_' + s])))
                    summary['reproduced_max_abs_diff'] = max(summary['reproduced_max_abs_diff'], float(diff))
                    acc[s]['pv'].append(pv); acc[s]['bv'].append(bv)
            for s in subsets:
                pv = np.stack(acc[s]['pv']); bv = np.concatenate(acc[s]['bv'])
                cell = {}
                for qi, q in enumerate(BUDGETS):
                    c = {'rules': {r: stat(pv[:, qi, j], bv[:, qi, j]) for j, r in enumerate(RULES)}, 'paired': {}}
                    for a, b in PAIRS:
                        ia, ib = RULES.index(a), RULES.index(b)
                        c['paired'][a + '-' + b] = stat(pv[:, qi, ia] - pv[:, qi, ib], bv[:, qi, ia] - bv[:, qi, ib])
                    i_r, i_v, i_2 = RULES.index('full_remaining'), RULES.index('full_terminal'), RULES.index('age_velocity')
                    tg = bv[:, qi, i_r] - bv[:, qi, i_v]; fg = bv[:, qi, i_r] - bv[:, qi, i_2]
                    c['ratio_within_resamples'] = {
                        'point_ratio_of_mean_gaps': float((pv[:, qi, i_r] - pv[:, qi, i_v]).mean() / (pv[:, qi, i_r] - pv[:, qi, i_2]).mean()),
                        'share_resamples_feature_gap_le_0': float(np.mean(fg <= 0)),
                        'share_resamples_target_gap_gt_feature_gap': float(np.mean(tg > fg))}
                    cell[str(q)] = c
                summary['cells'][f'{name}-{clock}-{s}'] = {'n_eval': len(subsets[s]), 'budgets': cell}
            print(name, clock, 'done', round(time.monotonic() - t0), flush=True)
    summary['wall_seconds'] = time.monotonic() - t0
    summary['input_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in [V6 / 'summary.json', Path(__file__)]}
    with (OUT / 'summary.json').open('x', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print('COMPLETE max_abs_diff', summary['reproduced_max_abs_diff'])


if __name__ == '__main__':
    main()
