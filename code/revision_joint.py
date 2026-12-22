"""Prespecified joint placebo diagnostics; never overwrites received results.

Protocol: artifact/docs/ANALYSIS-PROTOCOL.md in the project root.
Run: python -B revision_joint.py [--force]
Only aggregate JSON is released. Local cached pairs remain under artifact/work/.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '3')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
import x_effects as xf
from core import CFG, PROC
from x_experiment import Panel, NB
from x_queue import _ts

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / 'artifact/docs/ANALYSIS-PROTOCOL.md'
OUT = ROOT / 'artifact/results/revision-20261105'
WORK = ROOT / 'artifact/work/revision-20261105'
ARCHIVE = ROOT / 'artifact/results/rerun-20261011'
SEED = 20261105
REPLICATES = 2000
CORRECTIONS = ('gbm_xfit', 'gbm', 'linear', 'plain_H2')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def stable_order(score):
    return np.argsort(-np.asarray(score), kind='stable')


def rank_deciles(score):
    result = np.empty(len(score), int)
    result[stable_order(score)] = np.arange(len(score)) * 10 // len(score)
    return result


def common_deciles(score, edges):
    return np.searchsorted(edges, -np.asarray(score), side='right')


def eligibility(targets, ages, flag_bin, donors, count=20):
    """Return explicit risk-set masks and counts; never substitute a wider donor pool."""
    n_donors = np.searchsorted(np.sort(flag_bin[donors]), ages, side='right')
    age_ok = ages >= 1
    target_ok = flag_bin[targets] <= ages
    donor_ok = n_donors >= count + 1
    keep = age_ok & target_ok & donor_ok
    return keep, {'n_original': int(len(targets)), 'n_retained': int(keep.sum()),
                  'n_excluded_union': int((~keep).sum()),
                  'matching_age_below_one': int((~age_ok).sum()),
                  'target_not_yet_flagged': int((~target_ok).sum()),
                  'fewer_than_K_plus_one_eligible_donors': int((~donor_ok).sum()),
                  'minimum_eligible_donors': int(n_donors.min()),
                  'exclusion_reason_counts_overlap': True}


def strict_match(cum, logfol, flag_bin, donors, targets, ages, exclude_self):
    keep, audit = eligibility(targets, ages, flag_bin, donors)
    if not keep.all():
        raise ValueError('Unsupported risk set: ' + json.dumps(audit))
    matches, distances = xf.match(cum, logfol, flag_bin, donors, targets, ages, exclude_self)
    if np.any(flag_bin[matches] > ages[:, None]):
        raise AssertionError('Ineligible donor matched')
    if exclude_self and np.any(matches == targets[:, None]):
        raise AssertionError('Self matched')
    return matches, distances


def block_contributions(target_rows, donor_rows, target_numerator, target_denominator,
                        donor_residuals, weights, block_ids, n_blocks):
    """Joint identity-attached contributions; block_ids maps every actual post to a week.

    weights is n_targets x n_statistics. A reused post always uses the same block,
    including when it is also a placebo target. Residuals are signed and divided by K.
    """
    weights = np.asarray(weights, float)
    num = np.zeros((n_blocks, weights.shape[1]))
    den = np.zeros_like(num)
    donor_blocks = block_ids[donor_rows].ravel()
    for j in range(weights.shape[1]):
        residual = (donor_residuals * weights[:, j, None] / donor_rows.shape[1]).ravel()
        donor_term = np.bincount(donor_blocks, weights=residual, minlength=n_blocks)
        num[:, j] = donor_term + np.bincount(block_ids[target_rows], weights=weights[:, j] * target_numerator, minlength=n_blocks)
        den[:, j] = donor_term + np.bincount(block_ids[target_rows], weights=weights[:, j] * target_denominator, minlength=n_blocks)
    return num, den


def range_summary(point, draws, valid=None):
    draws = np.asarray(draws)
    good = np.isfinite(draws)
    if valid is not None:
        good &= valid
    invalid = int((~good).sum())
    finite_point = point is not None and bool(np.isfinite(point))
    return {'point': float(point) if finite_point else None,
            'percentile_sensitivity_range': np.quantile(draws, [.025, .975]).tolist() if invalid == 0 and finite_point else None,
            'invalid_draws': invalid,
            'status': 'supported' if invalid == 0 and finite_point else 'unsupported_or_invalid'}


def slope_summary(num_point, den_point, num_draws, den_draws, counts):
    """A missing stratum or nonpositive denominator is explicit, never silently dropped."""
    valid_point = bool(np.all(np.asarray(counts)[:5] > 0) and np.all(den_point[:5] > 0))
    valid = np.all(den_draws[:, :5] > 0, axis=1)
    x = np.arange(1., 6.)
    coeff = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        point = float(100 * (num_point[:5] / den_point[:5]) @ coeff) if valid_point else None
        draws = 100 * (num_draws[:, :5] / den_draws[:, :5]) @ coeff
    return point, draws, valid


def archived_tie(score, n):
    rng = np.random.default_rng(CFG['seed'] + 11)
    # Match the original RNG consumption without allocating its 1000 x n bootstrap.
    for _ in range(10):
        rng.integers(0, n, (100, n))
    tie = rng.random(n) * 1e-9
    return np.argsort(-(score + tie * (np.abs(score).max() + 1)), kind='stable')


def reconstruct():
    start = time.time()
    p = Panel()
    z = np.load(Path(PROC) / 'x_panel.npz')
    p.flag_h = z['flag_h']
    cum, fol = p.cum0, z['followers'].astype(float)
    logfol = np.log1p(fol)
    flag_bin = np.where(np.isfinite(p.flag_h), np.ceil(p.flag_h * 4), 10**6).astype(int)
    rng = np.random.default_rng(CFG['seed'])
    u = np.flatnonzero((p.group == 'untreated') & (p.flag_h < 36))
    half = rng.random(len(u)) < .5
    h1, h2 = u[half], u[~half]
    f = xf.fit_models(p, cum, logfol, h1, rng)
    print('models reconstructed', round(time.time() - start), flush=True)
    t = np.flatnonzero(p.group == 'treated')
    kt = np.floor(p.delay_h[t] * 4).astype(int)
    ok = (kt >= 8) & (kt <= 132) & (flag_bin[t] <= kt)
    t, kt = t[ok], kt[ok]
    first = cum[:, 4].astype(float)
    cuts = np.unique(np.quantile(first[np.r_[u, t]], np.arange(1, 20) / 20))
    vt = np.searchsorted(cuts, first[t], side='right')
    vp = np.searchsorted(cuts, first[h2], side='right')
    pl, kp = [], []
    for ventile in np.unique(vp):
        candidates, pool = h2[vp == ventile], kt[vt == ventile]
        if not len(pool):
            continue
        for row in candidates:
            for _ in range(5):
                k = int(rng.choice(pool))
                if flag_bin[row] <= k:
                    pl.append(row)
                    kp.append(k)
                    break
    pl, kp = np.asarray(pl), np.asarray(kp)
    selected = rng.choice(len(pl), min(len(t), len(pl)), replace=False)
    pl, kp = pl[selected], kp[selected]
    cache = {'created_s': z['created_s']}
    audits, pre = {}, {}
    for tag, rows, ages, exclude_self in [('treated', t, kt, False), ('placebo', pl, kp, True)]:
        _, audits[tag + '_main'] = eligibility(rows, ages, flag_bin, h2)
        matches, _ = strict_match(cum, logfol, flag_bin, h2, rows, ages, exclude_self)
        obs = p.V[rows] - cum[rows, ages]
        donor_outcome = p.V[matches] - cum[matches, ages[:, None]]
        scores, _ = xf.scores_at(p, f['mods_a'], rows, ages, fol)
        for name, val in {'rows': rows, 'ages': ages, 'matches': matches, 'observed': obs,
                          'rank': scores['pred_remaining'], 'velocity': scores['velocity']}.items():
            cache[tag + '_' + name] = val
        for correction in CORRECTIONS:
            if correction == 'plain_H2':
                mt, md = np.zeros(len(rows)), np.zeros(matches.shape)
            else:
                mt, md = xf.mu_values(f['mu'][correction], matches, rows, ages)
            residual = donor_outcome - md
            cache[tag + '_' + correction + '_mt'] = mt
            cache[tag + '_' + correction + '_residual'] = residual
        for back in (4, 8):
            matching_age = ages - back
            keep, audit = eligibility(rows, matching_age, flag_bin, h2)
            audits[tag + '_back' + str(back)] = audit
            rr, kk = rows[keep], matching_age[keep]
            mm, _ = strict_match(cum, logfol, flag_bin, h2, rr, kk, exclude_self)
            yy = cum[rr, kk + 4] - cum[rr, kk]
            mt, md = xf.mu_values(f['mu_w'], mm, rr, kk)
            residual = (cum[mm, (kk + 4)[:, None]] - cum[mm, kk[:, None]]) - md
            cf = mt + residual.mean(1)
            pre[tag + '_back' + str(back)] = {'n': len(rr), 'observed_over_corrected_minus_one': float(yy.sum() / cf.sum() - 1),
                                               'scope': 'Revised flag-eligible target risk set; fixed fitted one-hour correction; point diagnostic.'}
            print('eligible pre-display', tag, back, audit['n_retained'], flush=True)
        print('matched', tag, round(time.time() - start), flush=True)
    return cache, audits, pre


def composition(rows, ages, scores, deciles, created):
    records = []
    for d in range(10):
        keep = deciles == d
        dates = created[rows[keep]].astype('datetime64[s]').astype('datetime64[M]').astype(str)
        months, nn = np.unique(dates, return_counts=True)
        records.append({'decile': d + 1, 'n': int(keep.sum()),
                        'score_range': [float(scores[keep].min()), float(scores[keep].max())] if keep.any() else None,
                        'median_age_hours': float(np.median(ages[keep]) / 4) if keep.any() else None,
                        'creation_month_counts': dict(zip(months.tolist(), nn.tolist()))})
    return records


def analyse(cache, audits, pre):
    archive = json.loads((ARCHIVE / 'x_effects.json').read_text())
    repro = {}
    for tag, key in [('treated', 'noted_biascorr_xfit'), ('placebo', 'placebo_biascorr_xfit')]:
        y = cache[tag + '_observed']
        r0 = cache[tag + '_gbm_xfit_mt'] + cache[tag + '_gbm_xfit_residual'].mean(1)
        rho = float(1 - y.sum() / r0.sum())
        k = round(.1 * len(y))
        a, b = archived_tie(cache[tag + '_rank'], len(y)), archived_tie(cache[tag + '_velocity'], len(y))
        delta = r0 - y
        gap = float((delta[a[:k]].sum() - delta[b[:k]].sum()) / k)
        expected = archive[key]
        erho = expected['rho_hat']
        egap = expected['otsu_rai']['paired10']['pred_remaining-velocity']['point']
        passed = len(y) == expected['n'] and abs(rho - erho) <= 1e-6 and abs(gap - egap) <= .1
        repro[tag] = {'n': len(y), 'rho': rho, 'archived_rho': erho, 'absolute_rho_difference': abs(rho-erho),
                      'paired_top10': gap, 'archived_paired_top10': egap, 'passed': passed}
    write_json(OUT / 'reproduction.json', repro)
    if not all(v['passed'] for v in repro.values()):
        raise RuntimeError('Archived reproduction gate failed; see reproduction.json')

    involved = np.unique(np.concatenate([cache[tag + suffix].ravel() for tag in ('treated', 'placebo') for suffix in ('_rows', '_matches')]))
    raw_week = (cache['created_s'] - _ts('2022-12-26T00:00:00')) // (7 * 86400)
    occupied = np.unique(raw_week[involved])
    block_ids = np.searchsorted(occupied, raw_week)
    n_blocks = len(occupied)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(n_blocks, size=(REPLICATES, n_blocks))
    multiplicity = np.array([np.bincount(d, minlength=n_blocks) for d in draws], float)
    edges = np.quantile(-cache['treated_rank'], np.arange(1, 10) / 10)
    out = {'protocol': 'Frozen 2026-11-05 before new model fitting; see ANALYSIS-PROTOCOL.md.',
           'scope': 'Constructed-group estimator diagnostic, not placebo-corrected causal heterogeneity. Forecasts, matches, scores, selections and thresholds fixed.',
           'uncertainty': 'Fixed-estimator creation-week sensitivity ranges; shared week weights across every actual target/donor identity.',
           'primary_correction': 'gbm_xfit', 'primary_strata': 'common_treated_score_thresholds',
           'block_count': n_blocks, 'block_span_indices': [int(occupied.min()), int(occupied.max())],
           'replicates': REPLICATES, 'seed': SEED, 'common_negative_score_edges': edges.tolist(),
           'eligibility': audits, 'revised_pre_display': pre, 'reproduction': repro, 'composition': {}, 'results': {}}
    for strata in ('common_treated_score_thresholds', 'group_specific_rank_deciles'):
        deciles = {tag: common_deciles(cache[tag + '_rank'], edges) if strata.startswith('common') else rank_deciles(cache[tag + '_rank']) for tag in ('treated','placebo')}
        out['composition'][strata] = {tag: composition(cache[tag+'_rows'],cache[tag+'_ages'],cache[tag+'_rank'],deciles[tag],cache['created_s']) for tag in deciles}
        out['results'][strata] = {}
        for correction in CORRECTIONS:
            values = {}
            for tag in ('treated','placebo'):
                rows, matches = cache[tag+'_rows'], cache[tag+'_matches']
                mt, residual, y = cache[tag+'_'+correction+'_mt'], cache[tag+'_'+correction+'_residual'], cache[tag+'_observed']
                r0 = mt + residual.mean(1)
                W = np.column_stack([(deciles[tag] == d).astype(float) for d in range(10)])
                nsel = round(.1 * len(rows))
                policy = np.zeros(len(rows)); policy[stable_order(cache[tag+'_rank'])[:nsel]] += 1/nsel
                policy[stable_order(cache[tag+'_velocity'])[:nsel]] -= 1/nsel
                W = np.column_stack([W, policy, np.ones(len(rows))])
                num, den = block_contributions(rows,matches,mt-y,mt,residual,W,block_ids,n_blocks)
                n0, d0 = num.sum(0), den.sum(0)
                direct_n, direct_d = W.T @ (r0-y), W.T @ r0
                if not (np.allclose(n0,direct_n,rtol=1e-10,atol=1e-5) and np.allclose(d0,direct_d,rtol=1e-10,atol=1e-5)):
                    raise AssertionError('Contribution reconstruction failed')
                nd, dd = multiplicity @ num, multiplicity @ den
                counts = np.bincount(deciles[tag],minlength=10)
                point, bs, valid = slope_summary(n0,d0,nd,dd,counts)
                slope = range_summary(point,bs,valid)
                slope['nonpositive_denominator_draws_by_top5_stratum'] = (dd[:,:5] <= 0).sum(0).tolist()
                values[tag] = {'slope_pp_per_decile':slope,
                               'policy_remaining_minus_velocity':range_summary(n0[10],nd[:,10]),
                               'policy_original_selected_count':nsel,
                               'rho':range_summary(n0[11]/d0[11] if d0[11]>0 else None,nd[:,11]/dd[:,11],dd[:,11]>0),
                               'decile_ratios':[float(a/b) if b>0 else None for a,b in zip(n0[:10],d0[:10])],
                               'contribution_max_absolute_error':float(max(np.abs(n0-direct_n).max(),np.abs(d0-direct_d).max()))}
                values[tag]['_slope_draws'],values[tag]['_slope_valid'] = bs,valid
                values[tag]['_policy_draws'] = nd[:,10]
            a,b = values['treated'],values['placebo']
            pa,pb = a['slope_pp_per_decile']['point'],b['slope_pp_per_decile']['point']
            values['treated_minus_placebo_slope_pp_per_decile'] = range_summary(pa-pb if pa is not None and pb is not None else None,a['_slope_draws']-b['_slope_draws'],a['_slope_valid']&b['_slope_valid'])
            values['treated_minus_placebo_policy'] = range_summary(a['policy_remaining_minus_velocity']['point']-b['policy_remaining_minus_velocity']['point'],a['_policy_draws']-b['_policy_draws'])
            for tag in ('treated','placebo'):
                for key in ('_slope_draws','_slope_valid','_policy_draws'):values[tag].pop(key)
            out['results'][strata][correction] = values
    return out


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--force',action='store_true'); args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);WORK.mkdir(parents=True,exist_ok=True)
    binding = {f.resolve().relative_to(ROOT).as_posix():sha(f) for f in [Path(PROC)/'x_panel.npz',ROOT/'artifact/code/config.json',ROOT/'artifact/code/core.py',ROOT/'artifact/code/x_effects.py',ROOT/'artifact/code/x_experiment.py',ROOT/'artifact/code/x_queue.py',ARCHIVE/'x_effects.json',Path(__file__),PROTOCOL]}
    environment={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'threads':{k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']}}
    cache_file,meta_file = WORK/'joint_pairs.npz',WORK/'cache_binding.json'
    if cache_file.exists() and meta_file.exists() and not args.force:
        meta=json.loads(meta_file.read_text())
        if meta['binding']!=binding:raise RuntimeError('Cache source binding changed; explicitly use --force to reconstruct')
        cache=dict(np.load(cache_file));audits,pre=meta['eligibility'],meta['pre_display']
    else:
        cache,audits,pre=reconstruct()
        np.savez_compressed(cache_file,**cache)
        meta={'binding':binding,'eligibility':audits,'pre_display':pre,'fitting_environment':environment}
        write_json(meta_file,meta)
    out=analyse(cache,audits,pre)
    out['provenance']={'binding':binding,'analysis_environment':environment,'fitting_environment':meta['fitting_environment'],'local_cache':'artifact/work/revision-20261105/joint_pairs.npz; excluded from release'}
    write_json(OUT/'joint_diagnostics.json',out)
    primary=out['results'][out['primary_strata']][out['primary_correction']]
    print(json.dumps({'reproduction':'passed','primary_slope_difference':primary['treated_minus_placebo_slope_pp_per_decile'],'primary_policy_difference':primary['treated_minus_placebo_policy']},indent=2),flush=True)


if __name__=='__main__':main()
