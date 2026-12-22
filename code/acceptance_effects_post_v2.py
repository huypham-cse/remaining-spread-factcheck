"""Frozen-primary supplementary diagnostics. Never writes manuscript/figure/source inputs."""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import argparse
import hashlib
import json
import pickle
import platform
from pathlib import Path
import numpy as np
import scipy
import sklearn
from core import PROC
from x_experiment import Panel
from x_queue import learner, _ts
from acceptance_effects_v2 import roles, selection, match_calendar, ids_hash, range_summary

ROOT = Path(__file__).resolve().parents[2]
SPACE = ROOT.parents[1]
PRIMARY = ROOT / 'artifact/work/acceptance-v2/effects-r3'
RESULT = ROOT / 'artifact/results/acceptance-v2/effects'
WORK = ROOT / 'artifact/work/acceptance-v2/effects-post-r2'
OUT = ROOT / 'artifact/results/acceptance-v2/effects-post/r2'
PROTOCOL = SPACE / 'revision-work/A2-A3-POST-PROTOCOL.md'
NAMES = ('log_gbm', 'linear', 'poisson')
TAGS = ('treated', 'placebo')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def write(path, value):
    failures = []
    def clean(x, name=''):
        if isinstance(x, dict): return {k: clean(v, name+'/'+str(k)) for k, v in x.items()}
        if isinstance(x, (list, tuple)): return [clean(v, name+'/'+str(i)) for i, v in enumerate(x)]
        if isinstance(x, np.ndarray): return clean(x.tolist(), name)
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, (float, np.floating)) and not np.isfinite(x):
            failures.append(name)
            return None
        if isinstance(x, (np.bool_,)): return bool(x)
        return x
    safe = clean(value)
    if failures: safe['_nonfinite_fields'] = {'status': 'unsupported_fields', 'paths': failures}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(safe, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)


def selected_weights(rank, velocity):
    a, k = selection(rank, .1)
    b, _ = selection(velocity, .1)
    return (a-b)/k if k else None, k, a, b


def identity_terms(rows, matches, target, residual, weights, n):
    target_term = np.bincount(rows, weights=weights*target, minlength=n)
    donor_term = np.bincount(matches.ravel(),
                            weights=(weights[:, None]*residual/matches.shape[1]).ravel(), minlength=n)
    return target_term, donor_term, target_term+donor_term


def concentration(values, point):
    v = np.asarray(values)
    absolute = np.abs(v)
    n = max(1, int(np.ceil(.01*len(v))))
    total = absolute.sum()
    remove = point-v
    return {'n_involved': len(v), 'sum': float(v.sum()), 'sum_absolute': float(total),
            'max_absolute': float(absolute.max()) if len(v) else None,
            'top1pct_absolute_share': float(np.sort(absolute)[-n:].sum()/total) if total else 0.,
            'contribution_removal_min': float(remove.min()) if len(v) else None,
            'contribution_removal_max': float(remove.max()) if len(v) else None,
            'contribution_removal_sign_reversals': int((remove*point < 0).sum())}


def moments(observed, prediction):
    observed, prediction = np.asarray(observed), np.asarray(prediction)
    record = {'n': len(observed), 'negative_predictions': int((prediction < 0).sum()),
              'nonfinite_predictions': int((~np.isfinite(prediction)).sum())}
    if not len(observed) or not np.isfinite(prediction).all():
        record['status'] = 'unsupported_empty_or_nonfinite'
        return record
    err = prediction-observed
    record.update(status='finite', mean_observed=float(observed.mean()), mean_prediction=float(prediction.mean()),
                  mean_residual=float(err.mean()), mae=float(np.abs(err).mean()),
                  rmse=float(np.sqrt(np.mean(err**2))),
                  aggregate_reduction_ratio=float(err.sum()/prediction.sum()) if np.isfinite(prediction.sum()) and prediction.sum()>0 else None,
                  ratio_status='supported' if np.isfinite(prediction.sum()) and prediction.sum()>0 else 'unsupported_denominator')
    return record


def primary_diagnostics(pairs, ids, created):
    months = created.astype('datetime64[s]').astype('datetime64[M]').astype(str)
    weeks = created//(7*86400)
    involved = np.unique(np.concatenate([pairs[t+'_rows'] for t in TAGS]+[pairs[t+'_matches'].ravel() for t in TAGS]))
    summary, columns, keys, points = {}, [], [], []
    for name in NAMES:
        summary[name] = {}
        for tag in TAGS:
            rows, mm = pairs[tag+'_rows'], pairs[tag+'_matches']
            mt, residual = pairs[tag+'_'+name+'_mt'], pairs[tag+'_'+name+'_residual']
            observed, rank, velocity = pairs[tag+'_observed'], pairs[tag+'_rank'], pairs[tag+'_velocity']
            w, k, a, b = selected_weights(rank, velocity)
            r0 = mt+residual.mean(1)
            delta = r0-observed
            if w is None or not np.isfinite(r0).all():
                summary[name][tag] = {'status': 'unsupported_k_or_nonfinite', 'n': len(rows), 'k': k,
                                      'nonfinite_counterfactuals': int((~np.isfinite(r0)).sum())}
                continue
            point = float(w@delta)
            tt, dd, cc = identity_terms(rows, mm, mt-observed, residual, w, len(ids))
            assert np.isclose(cc.sum(), point, rtol=1e-8, atol=1e-6)
            actual = np.unique(np.r_[rows, mm.ravel()])
            used_weeks, week_map = np.unique(weeks[actual], return_inverse=True)
            wc = np.bincount(week_map, weights=cc[actual], minlength=len(used_weeks))
            by_month = {}
            for month in np.unique(months[rows]):
                keep = months[rows] == month
                mw, mk, ma, mb = selected_weights(rank[keep], velocity[keep])
                by_month[month] = {'n': int(keep.sum()), 'global_selected_R_n': int(a[keep].sum()),
                                   'global_selected_velocity_n': int(b[keep].sum()),
                                   'global_selection_contribution': float(w[keep]@delta[keep]),
                                   'global_denominator_k': k, 'within_month_k': mk,
                                   'within_month_reranked_contrast': float(mw@delta[keep]) if mw is not None else None,
                                   'within_month_status': 'supported' if mw is not None else 'unsupported_zero_k'}
            assert np.isclose(sum(m['global_selection_contribution'] for m in by_month.values()), point)
            bounded = np.maximum(r0, 0)
            summary[name][tag] = {'status': 'finite', 'n': len(rows), 'k': k, 'point': point,
                'monthly': by_month,
                'leverage': {'target_component': concentration(tt[actual], point),
                             'donor_component': concentration(dd[actual], point),
                             'net_actual_identity': concentration(cc[actual], point),
                             'net_creation_week': concentration(wc, point),
                             'scope': 'signed actual-identity contributions; removal keeps k/fits/matches/selections fixed; no rematching'},
                'nonnegative_counterfactual_sensitivity': {
                    'estimator_changed': True, 'affected_n': int((r0<0).sum()),
                    'original_counterfactual_sum': float(r0.sum()), 'bounded_counterfactual_sum': float(bounded.sum()),
                    'bounded_contrast': float(w@(bounded-observed)),
                    'contrast_change': float(w@(bounded-r0)),
                    'scope': 'R0 floored at zero; effects are still allowed to be negative; original result retained'}}
            columns.append(cc[involved]); keys.append(name+'/'+tag); points.append(point)
    draws = np.empty((2000, len(columns)))
    if columns:
        matrix = np.column_stack(columns)
        rng = np.random.default_rng(20261118)
        for j in range(2000):
            weight = np.bincount(rng.integers(0, len(involved), len(involved)), minlength=len(involved))
            draws[j] = weight@matrix
    sensitivity = {'draws': 2000, 'seed': 20261118, 'union_actual_identity_n': len(involved),
                   'scope': 'fixed-estimator identity multinomial sensitivity; not confidence intervals; not creation-week inference',
                   'individual': {}, 'treated_minus_placebo': {}}
    for j, key in enumerate(keys): sensitivity['individual'][key] = range_summary(points[j], draws[:, j])
    for name in NAMES:
        if all(name+'/'+t in keys for t in TAGS):
            a, b = [keys.index(name+'/'+t) for t in TAGS]
            sensitivity['treated_minus_placebo'][name] = range_summary(points[a]-points[b], draws[:, a]-draws[:, b])
        else: sensitivity['treated_minus_placebo'][name] = {'status': 'unsupported_correction'}
    return summary, sensitivity


def characteristics(p, rows, ages, created):
    if not len(rows): return {'n': 0}
    return {'n': len(rows), 'mean_age_h': float(ages.mean()/4),
            'mean_log1p_followers': float(p.logfol[rows].mean()),
            'mean_first_hour_count': float(p.cum0[rows, 4].mean()),
            'month_counts': {str(m): int((created[rows].astype('datetime64[s]').astype('datetime64[M]')==m).sum())
                             for m in np.unique(created[rows].astype('datetime64[s]').astype('datetime64[M]'))}}


def one_hour_fit(p, flag, created, ids):
    order = np.argsort(ids, kind='stable')
    hist = order[(p.group[order]=='untreated') & (p.flag_h[order]<36) &
                 (created[order]+36*3600<_ts('2024-01-01')) & (flag[order]<=143)]
    _, correction, _ = roles(hist, 20261106)
    receipt = json.loads((RESULT/'roles-20261106.json').read_text())
    assert ids_hash(ids[correction]) == receipt['id_hashes'][1]
    kept = correction[np.maximum(1, flag[correction])<=140]
    rr = np.repeat(kept, 4)
    lo = np.maximum(1, flag[rr])
    kk = lo+(np.random.default_rng(20261117).random(len(rr))*(141-lo)).astype(int)
    assert np.all((kk>=lo)&(kk<=140))
    role = {'primary_correction_n': len(correction), 'retained_onehour_n': len(kept),
            'excluded_late_flag_n': len(correction)-len(kept), 'age_rows_n': len(rr),
            'primary_correction_ids_hash': ids_hash(ids[correction]), 'retained_ids_hash': ids_hash(ids[kept]),
            'ages_sha256': hashlib.sha256(kk.tobytes()).hexdigest(), 'age_seed': 20261117,
            'model_seed': 3, 'status': 'before_fit'}
    write(OUT/'onehour-fit-role.json', role)
    path = WORK/'onehour-model.pkl'
    if path.exists(): return pickle.loads(path.read_bytes()), role
    x = p.at(rr, kk)[0]
    y = p.cum0[rr, kk+4]-p.cum0[rr, kk]
    model = learner(3).fit(x, np.log1p(y))
    smear = float(np.exp(np.log1p(y[:40000])-model.predict(x[:40000])).mean())
    fitted = {'model': model, 'smear': smear}
    path.write_bytes(pickle.dumps(fitted))
    return fitted, role


def onehour_prediction(p, fitted, rows, ages):
    return np.expm1(fitted['model'].predict(p.at(rows, ages)[0]))*fitted['smear']


def predisplay(p, pairs, fitted, flag, created, ids):
    p.ids = ids  # Frozen calendar matcher also records original-ID support hashes.
    order = np.argsort(ids, kind='stable')
    donors = order[(p.group[order]=='untreated')&(created[order]>=_ts('2024-01-01'))&(p.flag_h[order]<36)]
    output = {}
    for back in (4, 8):
        output[str(back)] = {}
        for tag in TAGS:
            rows, starts = pairs[tag+'_rows'], pairs[tag+'_ages']-back
            ok = (starts>=1)&(flag[rows]<=starts)
            valid_rows, valid_starts = rows[ok], starts[ok]
            keep, mm, _, audit = match_calendar(p, donors, valid_rows, valid_starts, flag, created, 28)
            rr, kk = valid_rows[keep], valid_starts[keep]
            w, k, a, b = selected_weights(pairs[tag+'_rank'], pairs[tag+'_velocity'])
            full_keep = np.flatnonzero(ok)[keep]
            rec = {'original_n': len(rows), 'target_age_flag_eligible_n': int(ok.sum()), 'matching_support': audit,
                   'retained': characteristics(p, rr, kk, created),
                   'target_ineligible': characteristics(p, rows[~ok], starts[~ok], created),
                   'donor_unsupported': characteristics(p, valid_rows[~keep], valid_starts[~keep], created),
                   'full_global_k': k, 'retained_global_R_selected_n': int(a[full_keep].sum()),
                   'retained_global_velocity_selected_n': int(b[full_keep].sum()),
                   'scope': 'one-hour pre-display diagnostic; same frozen primary selection and denominator on retained subset; no effect identification'}
            if not len(rr) or w is None:
                rec['status'] = 'unsupported_empty_or_zero_k'
                output[str(back)][tag] = rec
                continue
            observed = p.cum0[rr, kk+4]-p.cum0[rr, kk]
            donor_y = p.cum0[mm, kk[:, None]+4]-p.cum0[mm, kk[:, None]]
            mt = onehour_prediction(p, fitted, rr, kk)
            md = np.empty(mm.shape)
            for age in np.unique(kk):
                ix = np.flatnonzero(kk==age)
                unique, inverse = np.unique(mm[ix].ravel(), return_inverse=True)
                md[ix] = onehour_prediction(p, fitted, unique, np.full(len(unique), age))[inverse].reshape(len(ix), 20)
            for name, counterfactual in [('raw_donor_mean', donor_y.mean(1)),
                                          ('onehour_gbm_corrected', mt+(donor_y-md).mean(1))]:
                diagnostic = moments(observed, counterfactual)
                diagnostic['partial_cohort_fixed_global_policy_contrast'] = float(w[full_keep]@(counterfactual-observed)) if np.isfinite(counterfactual).all() else None
                rec[name] = diagnostic
            rec['target_raw_forecast_calibration'] = moments(observed, mt)
            rec['donor_raw_forecast_calibration'] = moments(donor_y.ravel(), md.ravel())
            output[str(back)][tag] = rec
        joint = {}
        for method in ('raw_donor_mean', 'onehour_gbm_corrected'):
            tr = output[str(back)]['treated'].get(method, {})
            pl = output[str(back)]['placebo'].get(method, {})
            if all('mean_residual' in x for x in (tr, pl)):
                joint[method] = {'mean_residual_difference': tr['mean_residual']-pl['mean_residual'],
                    'partial_fixed_policy_contrast_difference': tr['partial_cohort_fixed_global_policy_contrast']-pl['partial_cohort_fixed_global_policy_contrast'],
                    'scope': 'different retained group populations; descriptive residual contrast; no confidence interval'}
            else:
                joint[method] = {'status': 'unsupported_group'}
        output[str(back)]['treated_minus_placebo'] = joint
    return output


def self_test():
    tt, dd, net = identity_terms(np.array([0, 1]), np.array([[1], [0]]),
                                 np.array([3., 5.]), np.array([[7.], [-3.]]), np.ones(2), 2)
    np.testing.assert_allclose(net, [0., 12.])
    np.testing.assert_allclose(tt+dd, net)
    assert concentration(net, 12.)['contribution_removal_min'] == 0.
    assert moments(np.ones(2), np.array([1., np.inf]))['status'] == 'unsupported_empty_or_nonfinite'
    print('PASS: actual-identity cancellation, component conservation, fixed-k removal, nonfinite failure')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--allow-onehour-fit', action='store_true', help='Use only after root-agent protocol signoff; not a user approval flow')
    args = ap.parse_args()
    if args.self_test: return self_test()
    sources = [PRIMARY/'primary_pairs.npz', PRIMARY/'models-20261106.pkl', RESULT/'roles-20261106.json',
               RESULT/'execution_manifest.json', Path(PROC)/'x_panel.npz', Path(__file__), PROTOCOL,
               ROOT/'artifact/code/acceptance_effects_v2.py', ROOT/'artifact/code/core.py', ROOT/'artifact/code/config.json',
               ROOT/'artifact/code/x_experiment.py', ROOT/'artifact/code/x_queue.py', ROOT/'artifact/code/x_effects.py']
    missing = [str(p) for p in sources if not p.exists()]
    if missing:
        print(json.dumps({'status': 'pending_primary_artifacts', 'missing': missing}, indent=2))
        return
    env = {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
           'OMP_NUM_THREADS': os.environ['OMP_NUM_THREADS'], 'OPENBLAS_NUM_THREADS': os.environ['OPENBLAS_NUM_THREADS'], 'MKL_NUM_THREADS': os.environ['MKL_NUM_THREADS']}
    binding = {'source_hashes': {str(s): digest(s) for s in sources}, 'environment': env,
               'primary_signature': json.loads((RESULT/'execution_manifest.json').read_text())['signature']}
    assert json.loads((RESULT/'roles-20261106.json').read_text())['binding'] == binding['primary_signature']
    binding['signature'] = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    WORK.mkdir(parents=True, exist_ok=True)
    cached = WORK/'binding.json'
    if cached.exists() and json.loads(cached.read_text())['signature'] != binding['signature']:
        raise RuntimeError('Supplementary binding changed; preserve evidence and use a separately versioned directory')
    write(cached, binding)
    write(OUT/'execution_manifest.json', binding)
    z = np.load(Path(PROC)/'x_panel.npz')
    ids, created = z['ids'], z['created_s'].astype(np.int64)
    pairs = np.load(PRIMARY/'primary_pairs.npz')
    assert np.array_equal(created, pairs['created_s'])
    for tag in TAGS:
        assert np.all(np.diff(ids[pairs[tag+'_rows']])>0)
    summary, sensitivity = primary_diagnostics(pairs, ids, created)
    write(OUT/'monthly-leverage-bounds.json', summary)
    write(OUT/'identity-multinomial-sensitivity.json', sensitivity)
    if not args.allow_onehour_fit:
        write(OUT/'predisplay-status.json', {'status': 'awaiting_internal_protocol_signoff_before_onehour_fit'})
        print('Primary-pair diagnostics complete; one-hour fitting not requested')
        return
    p = Panel()
    p.flag_h = z['flag_h']
    flag = np.where(np.isfinite(p.flag_h), np.ceil(p.flag_h*4), 1000000).astype(int)
    fitted, role = one_hour_fit(p, flag, created, ids)
    output = predisplay(p, pairs, fitted, flag, created, ids)
    write(OUT/'predisplay-onehour.json', {'role': role, 'diagnostics': output, 'scope': 'exploratory pre-display outcome diagnostic; no treatment-effect identification'})
    write(OUT/'predisplay-status.json', {'status': 'complete', 'model_sha256': digest(WORK/'onehour-model.pkl')})
    print('COMPLETE supplementary diagnostics')


if __name__ == '__main__':
    main()
