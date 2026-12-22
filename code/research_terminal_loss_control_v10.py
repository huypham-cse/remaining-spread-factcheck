"""v10 P1.6 control: does the rumour residual R - (V-N) survive a better terminal conversion?

Protocol: revision-work/EXECUTION-v10/TERMINAL-LOSS-CONTROL-PROTOCOL.md (written before fitting).
Reuses the saved v6 cross-source decision ages, folds, learner settings, seeds and bootstrap
indices. Refits the log1p terminal model only to obtain training residuals for Duan smearing
(and asserts it reproduces the saved held-out scores), and fits Poisson-loss terminal and
remaining models. Writes only to a new results namespace.

Usage: python research_terminal_loss_control_v10.py [--smoke]
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'
import hashlib, json, sys, time, platform
from pathlib import Path
import numpy as np, sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from core import Cascades, CFG

LIMITER = threadpool_limits(1)
ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'artifact/work/research-v6/cross-source'
OUT = ROOT / 'artifact/results/research-v10/terminal-loss-control'
BUDGETS = (.05, .1, .2); N_DRAWS = 40; N_BOOT = 200
OLD = ('full_remaining', 'age_velocity', 'full_terminal', 'velocity', 'velocity_horizon', 'size_so_far', 'oracle_terminal')
NEW = ('converted_terminal', 'smeared_converted', 'poisson_converted', 'poisson_remaining')
RULES = OLD + NEW
PAIRS = (('full_remaining', 'full_terminal'), ('full_remaining', 'age_velocity'),
         ('converted_terminal', 'full_terminal'), ('full_remaining', 'converted_terminal'),
         ('smeared_converted', 'converted_terminal'), ('full_remaining', 'smeared_converted'),
         ('poisson_converted', 'full_terminal'), ('full_remaining', 'poisson_converted'),
         ('poisson_remaining', 'poisson_converted'), ('poisson_remaining', 'full_remaining'))


def learner(seed, loss='squared_error'):
    return HistGradientBoostingRegressor(loss=loss, max_iter=200, learning_rate=.08, max_leaf_nodes=31,
                                         min_samples_leaf=50, random_state=seed)


def stream(dataset, clock, draw, tag):
    return np.random.default_rng(np.random.SeedSequence([20261141, dataset, clock, draw, tag]))


def tie_ranks(ids):
    ids = np.asarray(ids).astype(str); o = np.lexsort((np.arange(len(ids)), ids))
    r = np.empty(len(ids), int); r[o] = np.arange(len(ids)); return r


def metrics(scores, gain, ties, indices):
    idx = np.asarray(indices, int); g = np.asarray(gain)[idx]; ranks = np.asarray(ties)[idx]; n = idx.shape[1]
    kk = np.array([max(1, round(q * n)) for q in BUDGETS])
    best = np.cumsum(np.sort(g, axis=1)[:, ::-1], axis=1)[:, kk - 1]
    sums = np.empty((len(idx), len(BUDGETS), len(RULES)))
    for j, name in enumerate(RULES):
        order = np.lexsort((ranks, -np.asarray(scores[name])[idx]), axis=1)
        sums[:, :, j] = np.cumsum(np.take_along_axis(g, order, axis=1), axis=1)[:, kk - 1]
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(best[:, :, None] > 0, sums / best[:, :, None], np.nan)


def stat(point, boot):
    p = np.asarray(point, float); z = np.asarray(boot, float).ravel()
    ok = np.isfinite(z).all() and np.isfinite(p).all()
    return {'point': float(p.mean()), 'conditional_mixture_range': np.percentile(z, [2.5, 97.5]).tolist() if ok else None}


def main(smoke=False):
    if not smoke:
        if OUT.exists(): raise RuntimeError('preserve prior run')
        OUT.mkdir(parents=True)
    t0 = time.monotonic()
    desc = json.loads((ROOT / 'artifact/results/descriptives.json').read_text())
    checks = {'max_abs_refit_vs_saved_terminal_score': 0.0, 'max_abs_old_rule_value_diff': 0.0, 'fold_ids_match': True, 'remaining_match': True}
    summary = {'cells': {}, 'checks': checks, 'fits': 0,
               'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'sklearn': sklearn.__version__}}
    cells = (('twitter', 'matched'),) if smoke else tuple((n, c) for n in ('twitter', 'weibo') for c in ('matched', 'raw'))
    for name, clock in cells:
        di = ('twitter', 'weibo').index(name); ci = ('matched', 'raw').index(clock)
        base = Cascades(name)
        scale = float(desc[name]['false']['matched_scale']) if clock == 'matched' else 1.
        H = 36 * 60 * scale; window = 60 * scale; C = base.truncated(H); ids_rank = tie_ranks(C.ids)
        subsets = {'false': np.flatnonzero(C.labels == CFG['primary_label']), 'all': np.arange(C.n)}
        acc = {s: {'pv': [], 'bv': []} for s in subsets}; smear_factors = []
        for d in range(1 if smoke else N_DRAWS):
            td = time.monotonic()
            z = np.load(WORK / f'{name}-{clock}' / f'draw-{d:02d}.npz')
            tau = z['tau']; x, _, n, v = C.features(tau, window); y = C.V - n
            checks['remaining_match'] &= bool(np.array_equal(y, z['remaining']))
            seed = 20261005 + 1000 * d; folds = list(KFold(5, shuffle=True, random_state=seed).split(x))
            fid = np.full(C.n, -1); [fid.__setitem__(te, i) for i, (tr, te) in enumerate(folds)]
            checks['fold_ids_match'] &= bool(np.array_equal(fid, z['fold']))
            new = {r: np.empty(C.n) for r in ('smeared_converted', 'poisson_converted', 'poisson_remaining')}
            for tr, te in folds:
                m = learner(seed).fit(x[tr], np.log1p(C.V[tr]))
                pte = m.predict(x[te])
                checks['max_abs_refit_vs_saved_terminal_score'] = max(checks['max_abs_refit_vs_saved_terminal_score'],
                    float(np.max(np.abs(pte - z['score_full_terminal'][te]))))
                f = float(np.mean(np.exp(np.log1p(C.V[tr]) - m.predict(x[tr])))); smear_factors.append(f)
                new['smeared_converted'][te] = f * np.exp(pte) - 1 - n[te]
                new['poisson_converted'][te] = learner(seed, 'poisson').fit(x[tr], C.V[tr]).predict(x[te]) - n[te]
                new['poisson_remaining'][te] = learner(seed, 'poisson').fit(x[tr], y[tr]).predict(x[te])
                summary['fits'] += 3
            scores = {r: z['score_' + r] for r in OLD}
            scores['converted_terminal'] = np.expm1(scores['full_terminal']) - scores['size_so_far']
            scores.update(new)
            brng = stream(di, ci, d, 1)
            for s, ix in subsets.items():
                sv = {r: q[ix] for r, q in scores.items()}; sy = y[ix]; tie = ids_rank[ix]
                pv = metrics(sv, sy, tie, np.arange(len(ix))[None, :])[0]
                bi = brng.integers(0, len(ix), (N_BOOT, len(ix)))
                bv = np.concatenate([metrics(sv, sy, tie, bi[k:k + 25]) for k in range(0, N_BOOT, 25)])
                diff = max(np.nanmax(np.abs(pv[:, :len(OLD)] - z['point_value_' + s])), np.nanmax(np.abs(bv[:, :, :len(OLD)] - z['boot_value_' + s])))
                checks['max_abs_old_rule_value_diff'] = max(checks['max_abs_old_rule_value_diff'], float(diff))
                acc[s]['pv'].append(pv); acc[s]['bv'].append(bv)
            msg = f'{name} {clock} draw {d + 1} seconds {time.monotonic() - td:.1f} elapsed {time.monotonic() - t0:.0f} checks {checks}'
            print(msg, flush=True)
            if not smoke:
                with (OUT / 'execution.log').open('a', encoding='utf-8') as fh: fh.write(msg + '\n')
        for s in subsets:
            pv = np.stack(acc[s]['pv']); bv = np.concatenate(acc[s]['bv']); cell = {}
            for qi, q in enumerate(BUDGETS):
                c = {'rules': {r: stat(pv[:, qi, j], bv[:, qi, j]) for j, r in enumerate(RULES)}, 'paired': {}}
                for a, b in PAIRS:
                    ia, ib = RULES.index(a), RULES.index(b)
                    c['paired'][a + '-' + b] = stat(pv[:, qi, ia] - pv[:, qi, ib], bv[:, qi, ia] - bv[:, qi, ib])
                cell[str(q)] = c
            summary['cells'][f'{name}-{clock}-{s}'] = {'n_eval': len(subsets[s]), 'budgets': cell}
        summary.setdefault('smearing_factor_range', {})[f'{name}-{clock}'] = [float(min(smear_factors)), float(max(smear_factors))]
    summary['wall_seconds'] = time.monotonic() - t0
    if smoke:
        b = summary['cells']['twitter-matched-false']['budgets']['0.1']['rules']
        print('SMOKE', {k: round(100 * b[k]['point'], 2) for k in RULES}, summary['smearing_factor_range'])
        return
    summary['input_sha256'] = {os.path.relpath(p, ROOT.parents[1]).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [Path(__file__), ROOT.parents[1] / 'revision-work/EXECUTION-v10/TERMINAL-LOSS-CONTROL-PROTOCOL.md',
         ROOT / 'artifact/results/research-v6/cross-source/summary.json']}
    with (OUT / 'summary.json').open('x', encoding='utf-8') as fh: json.dump(summary, fh, indent=2)
    print('COMPLETE', checks, round(summary['wall_seconds']))


if __name__ == '__main__':
    main('--smoke' in sys.argv)
