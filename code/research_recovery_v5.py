"""Retrospective real-path recovery and separately targeted randomized evaluation.

Outputs are isolated; target truth is revealed only after prediction seals exist.
No original source, manuscript, figure or prior result is written.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import hashlib
import json
import math
import pickle
import platform
import time
from pathlib import Path
import numpy as np
import scipy
import sklearn
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
SPACE = ROOT.parents[1]
PANEL = ROOT / 'artifact/data/processed/x_panel.npz'
OUT = ROOT / 'artifact/results/research-v5/recovery'
WORK = ROOT / 'artifact/work/research-v5/recovery'
PROTOCOL = SPACE / 'revision-work/EXECUTION-v5/RECOVERY-PROTOCOL.md'
SPLITS = (20261130, 20261131, 20261132)
FAMILIES = ('plain', 'log_gbm', 'linear', 'poisson')
RULES = ('full_history', 'age_velocity', 'velocity', 'velocity_horizon')
PAIRS = (('full_history', 'velocity'), ('full_history', 'age_velocity'),
         ('age_velocity', 'velocity'), ('full_history', 'velocity_horizon'))
SCENES = ('null', 'constant', 'acceleration', 'deceleration')
ORTHO_SCENES = SCENES[:3]
BUDGETS = (.05, .1, .2)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def array_hash(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def ids_hash(ids):
    return hashlib.sha256(('\n'.join(map(str, ids))+'\n').encode()).hexdigest()


def clean(value, failures, path=''):
    if isinstance(value, dict): return {str(k): clean(v, failures, path+'/'+str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v, failures, path+'/'+str(i)) for i, v in enumerate(value)]
    if isinstance(value, np.ndarray): return clean(value.tolist(), failures, path)
    if isinstance(value, np.integer): return int(value)
    if isinstance(value, np.bool_): return bool(value)
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value): failures.append(path); return None
        return float(value)
    return value


def write(path, value):
    failures = []
    safe = clean(value, failures)
    if failures: safe['_nonfinite_fields'] = {'status': 'unsupported_fields', 'paths': failures}
    data = (json.dumps(safe, indent=2, allow_nan=False)+'\n').encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data: raise RuntimeError('Refusing to replace different evidence: '+str(path))
        return
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_bytes(data)
    temp.replace(path)


def learner(seed, loss='squared_error'):
    return HistGradientBoostingRegressor(loss=loss, max_iter=200, learning_rate=.08,
                                        max_leaf_nodes=31, min_samples_leaf=50, random_state=seed)


class CompactPanel:
    """Cumulative counts plus uint8 last-nonzero bins; prefix methods never read V."""
    def __init__(self, cum, last, ids, group, flag_h, created, followers, verified):
        self.cum = cum
        self.last = last
        self.ids = ids
        self.group = group
        self.flag_h = flag_h
        self.flag = np.where(np.isfinite(flag_h), np.ceil(flag_h*4), 1000000).astype(int)
        self.created = created.astype(np.int64)
        self.logfol = np.log1p(followers.astype(float))
        self.verified = verified.astype(float)

    @classmethod
    def load(cls):
        z = np.load(PANEL)
        counts = z['counts']
        if np.any(counts < 0): raise ValueError('Negative source increments')
        cum64 = np.empty((len(counts), 145), np.uint64)
        cum64[:, 0] = 0
        np.cumsum(counts, axis=1, dtype=np.uint64, out=cum64[:, 1:])
        cum = cum64.astype(np.uint32) if cum64.max() <= np.iinfo(np.uint32).max else cum64
        if cum is not cum64: del cum64
        last = np.zeros((len(counts), 145), np.uint8)
        for k in range(1, 145): last[:, k] = np.where(counts[:, k-1] > 0, k, last[:, k-1])
        del counts
        return cls(cum, last, z['ids'], z['group'], z['flag_h'], z['created_s'], z['followers'], z['verified'])

    def prefix(self, rows, ages):
        rows, ages = np.asarray(rows), np.asarray(ages)
        if np.any((ages < 1) | (ages > 143)): raise ValueError('Prefix age outside1..143')
        def g(k): return self.cum[rows, np.clip(k, 0, 144)].astype(float)
        n = g(ages)
        last1, last4, last24 = n-g(ages-1), n-g(ages-4), n-g(ages-24)
        since = ages-self.last[rows, ages].astype(int)
        x = np.column_stack([np.log1p(n), np.log(ages/4.), np.log1p(last1), np.log1p(last4),
                             np.log1p(last24), np.log1p(g(np.minimum(ages, 1))),
                             np.log1p(g(np.minimum(ages, 4))), np.log1p(since),
                             g(ages//2)/np.maximum(n, 1), self.logfol[rows], self.verified[rows]])
        matching = np.column_stack([np.log1p(g(ages-j)) for j in (0, 2, 4, 8, 16)]+
                                   [np.log1p(g(ages//2)), self.logfol[rows]])
        acceleration = np.log1p(last4)-np.log1p(g(ages-4)-g(ages-8))
        return x, matching, last4, acceleration

    def remaining(self, rows, ages):
        # Used on R/N/D by fitting/evaluator; Q/E only in explicit truth-reveal stage.
        return self.cum[rows, 144].astype(float)-self.cum[rows, ages].astype(float)


def split_roles(pool, seed):
    pp = np.random.default_rng(seed).permutation(pool)
    sizes = [int(.2*len(pp)), int(.2*len(pp)), int(.4*len(pp)), int(.1*len(pp))]
    bounds = np.r_[0, np.cumsum(sizes), len(pp)]
    roles = {name: pp[bounds[j]:bounds[j+1]] for j, name in enumerate(('R', 'N', 'D', 'Q', 'E'))}
    assert len(np.unique(np.concatenate(list(roles.values())))) == len(pool)
    return roles


def sampled_training(rows, flag, seed):
    rr = np.repeat(rows, 4)
    lo = np.maximum(1, flag[rr])
    if np.any(lo > 143): raise ValueError('Ineligible training flag')
    age = lo+(np.random.default_rng(seed).random(len(rr))*(144-lo)).astype(int)
    return rr, age


def fixed_target_ages(pool, flag, n):
    ages = np.full(n, -1, int)
    lo = np.maximum(8, flag[pool])
    u = np.random.default_rng(20261133).random(len(pool))
    valid = lo <= 132
    ages[pool[valid]] = lo[valid]+(u[valid]*(133-lo[valid])).astype(int)
    return ages


def scalar_metrics(truth, prediction):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    out = {'n': len(truth), 'nonfinite': int((~np.isfinite(prediction)).sum()),
           'negative': int((prediction < 0).sum()), 'zero': int((prediction == 0).sum())}
    if not len(truth) or not np.isfinite(prediction).all():
        out['status'] = 'unsupported_empty_or_nonfinite'; return out
    err = prediction-truth
    out.update(status='finite', mean_truth=float(truth.mean()), mean_prediction=float(prediction.mean()),
               rmse=float(np.sqrt(np.mean(err**2))), mae=float(np.abs(err).mean()), mean_bias=float(err.mean()),
               relative_mean_bias=float(err.sum()/truth.sum()) if truth.sum()>0 else None)
    absolute = np.abs(err)
    out['top1pct_absolute_error_share'] = float(np.sort(absolute)[-max(1, math.ceil(.01*len(err))):].sum()/absolute.sum()) if absolute.sum() else 0.
    return out


def fit_bundle(data, roles, ages, index, seed_out, seed_work):
    fit_path = seed_work/'models.pkl'
    if fit_path.exists(): return pickle.loads(fit_path.read_bytes())
    rr, rk = sampled_training(roles['R'], data.flag, 20261134)
    nr, nk = sampled_training(roles['N'], data.flag, 20261135)
    write(seed_out/'training-before-fit.json', {
        'R_age_rows': len(rr), 'N_age_rows': len(nr), 'R_ages_sha256': array_hash(rk), 'N_ages_sha256': array_hash(nk),
        'R_training_seed': 20261134, 'N_training_seed': 20261135, 'status': 'before_fit'})
    rx, _, _, acc = data.prefix(rr, rk)
    ry = data.remaining(rr, rk)
    bundle = {'ranking': {'full_history': learner(1).fit(rx, np.log1p(ry)),
                          'age_velocity': learner(1).fit(rx[:, [1, 3]], np.log1p(ry))},
              'acceleration_mean': float(acc.mean()), 'acceleration_sd': float(acc.std()+1e-9), 'correction': {}}
    del rx, ry
    nx, nm, _, _ = data.prefix(nr, nk)
    ny = data.remaining(nr, nk)
    for name in ('log_gbm', 'linear', 'poisson'):
        try:
            if name == 'linear':
                xx = np.column_stack([nm, np.log(nk/4.)])
                model = Ridge(alpha=1.).fit(xx, np.log1p(ny))
                smear = float(np.exp(np.log1p(ny)-model.predict(xx)).mean())
            elif name == 'log_gbm':
                model = learner(2).fit(nx, np.log1p(ny))
                smear = float(np.exp(np.log1p(ny[:40000])-model.predict(nx[:40000])).mean())
            else:
                model = learner(2, 'poisson').fit(nx, ny); smear = None
            bundle['correction'][name] = {'model': model, 'smear': smear}
        except ValueError as exc:
            bundle['correction'][name] = {'failure': str(exc)}
    del nx, nm, ny
    # Assignment nuisances see one decision per independent N post and observed Y(A) only.
    nrows = roles['N'][ages[roles['N']] >= 0]
    na = ages[nrows]
    xx, _, _, ac = data.prefix(nrows, na)
    z = (ac-bundle['acceleration_mean'])/bundle['acceleration_sd']
    y0 = data.remaining(nrows, na)  # Generator only, not passed as two outcomes to a fitted model.
    bundle['orthogonal'] = {}
    assignment_records = {}
    for j, profile in enumerate(('randomized', 'prefix_selected')):
        e = np.full(len(nrows), .5) if j == 0 else .1+.8*expit(z)
        a = np.random.default_rng(20261210+100*index+j).random(len(nrows)) < e
        profile_models = {}
        assignment_records[profile] = {'N_n': len(nrows), 'treated': int(a.sum()), 'control': int((~a).sum()),
            'N_ids_sha256': ids_hash(data.ids[nrows]), 'A_sha256': array_hash(a), 'propensity_min': float(e.min()) if len(e) else None,
            'propensity_max': float(e.max()) if len(e) else None, 'assignment_seed': 20261210+100*index+j}
        write(seed_out/('orthogonal-'+profile+'-before-fit.json'), assignment_records[profile])
        try:
            if not a.any() or a.all(): raise ValueError('No observations in one generated N arm')
            m0 = learner(3, 'poisson').fit(xx[~a], y0[~a])
            for scene in ORTHO_SCENES:
                rho = effect_fraction(scene, z)
                observed = np.where(a, (1-rho)*y0, y0)
                try:
                    m1 = learner(4, 'poisson').fit(xx[a], observed[a])
                    profile_models[scene] = {'m0': m0, 'm1': m1}
                except ValueError as exc: profile_models[scene] = {'failure': str(exc)}
        except ValueError as exc:
            profile_models = {scene: {'failure': str(exc)} for scene in ORTHO_SCENES}
        bundle['orthogonal'][profile] = profile_models
    bundle['orthogonal_training'] = assignment_records
    fit_path.parent.mkdir(parents=True, exist_ok=True)
    fit_path.write_bytes(pickle.dumps(bundle))
    return bundle


def effect_fraction(scene, z):
    if scene == 'null': return np.zeros(len(z))
    if scene == 'constant': return np.full(len(z), .461)
    if scene == 'acceleration': return .1+.6*expit(z)
    if scene == 'deceleration': return .1+.6*expit(-z)
    raise ValueError(scene)


def predict_correction(bundle, name, x, matching, ages):
    if name == 'plain': return np.zeros(len(ages))
    fitted = bundle['correction'][name]
    if 'failure' in fitted: return np.full(len(ages), np.nan)
    xx = np.column_stack([matching, np.log(ages/4.)]) if name == 'linear' else x
    pred = fitted['model'].predict(xx)
    if name in ('log_gbm', 'linear'): pred = np.expm1(pred)*fitted['smear']
    return pred


def strict_matches(data, donor_rows, target_rows, target_ages):
    donor_rows = donor_rows[np.argsort(data.ids[donor_rows], kind='stable')]
    matches = np.full((len(target_rows), 20), -1, np.int32)
    count = np.zeros(len(target_rows), int)
    distance = np.full(len(target_rows), np.nan)
    for k in np.unique(target_ages):
        ix = np.flatnonzero(target_ages == k)
        donors = donor_rows[data.flag[donor_rows] <= k]
        xd = data.prefix(donors, np.full(len(donors), k))[1]
        xt = data.prefix(target_rows[ix], np.full(len(ix), k))[1]
        dates = data.created[donors]
        for loc, j in enumerate(ix):
            use = (np.abs(dates-data.created[target_rows[j]]) <= 28*86400) & (donors != target_rows[j])
            count[j] = int(use.sum())
            if count[j] < 21 or data.flag[target_rows[j]] > k: continue
            pool = donors[use]; xx = xd[use]
            dsq = np.sum(((xx-xt[loc])/(xx.std(0)+1e-9))**2, axis=1)
            best = np.argsort(dsq, kind='stable')[:20]
            matches[j] = pool[best]; distance[j] = float(np.sqrt(dsq[best]).mean())
        if int(k) % 25 == 0: print('matching age', int(k), 'targets', len(ix), flush=True)
    keep = np.all(matches >= 0, axis=1)
    if keep.any():
        assert np.all(data.flag[matches[keep]] <= target_ages[keep, None])
        assert np.all(np.abs(data.created[matches[keep]]-data.created[target_rows[keep], None]) <= 28*86400)
        assert not np.any(matches[keep] == target_rows[keep, None])
    def characteristics(rows, ages):
        if not len(rows): return {'n': 0}
        months, counts = np.unique(data.created[rows].astype('datetime64[s]').astype('datetime64[M]').astype(str), return_counts=True)
        return {'n': len(rows), 'mean_age_h': float(ages.mean()/4), 'mean_log_followers': float(data.logfol[rows].mean()),
                'month_counts': dict(zip(months, map(int, counts)))}
    audit = {'original_n': len(target_rows), 'retained_n': int(keep.sum()), 'excluded_n': int((~keep).sum()),
             'minimum_other_eligible_donors': int(count.min()) if len(count) else None,
             'retained_ids_sha256': ids_hash(data.ids[target_rows[keep]]),
             'excluded_ids_sha256': ids_hash(data.ids[target_rows[~keep]]),
             'retained': characteristics(target_rows[keep], target_ages[keep]),
             'excluded': characteristics(target_rows[~keep], target_ages[~keep]),
             'mean_matching_distance': float(distance[keep].mean()) if keep.any() else None}
    return np.flatnonzero(keep), matches[keep], audit


def seal_predictions(data, bundle, donors, rows, ages, tag, seed_out, seed_work):
    cache = seed_work/(tag+'-sealed.npz')
    receipt = seed_out/(tag+'-prediction-seal.json')
    if cache.exists():
        meta = json.loads(receipt.read_text())
        if sha(cache) != meta['prediction_sha256']: raise RuntimeError('Prediction seal changed')
        return dict(np.load(cache)), meta
    x, matching, velocity, acc = data.prefix(rows, ages)
    pred = {'rows_all': rows, 'ages_all': ages, 'z_all': (acc-bundle['acceleration_mean'])/bundle['acceleration_sd'],
            'score_full_history': bundle['ranking']['full_history'].predict(x),
            'score_age_velocity': bundle['ranking']['age_velocity'].predict(x[:, [1, 3]]),
            'score_velocity': velocity, 'score_velocity_horizon': velocity*(36-ages/4.)}
    keep, mm, support = strict_matches(data, donors, rows, ages)
    pred['retained_indices'], pred['matches'] = keep, mm
    for name in FAMILIES:
        pred['mt_'+name] = predict_correction(bundle, name, x[keep], matching[keep], ages[keep])
        pred['residual_'+name] = np.empty(mm.shape)
    for k in np.unique(ages[keep]):
        ix = np.flatnonzero(ages[keep] == k)
        unique, inverse = np.unique(mm[ix].ravel(), return_inverse=True)
        assert np.all(np.isin(unique, donors))
        ka = np.full(len(unique), k)
        dx, dm, _, _ = data.prefix(unique, ka)
        permitted_outcome = data.remaining(unique, ka)
        for name in FAMILIES:
            md = predict_correction(bundle, name, dx, dm, ka)
            pred['residual_'+name][ix] = (permitted_outcome-md)[inverse].reshape(len(ix), 20)
    if tag == 'E':
        for j, profile in enumerate(('randomized', 'prefix_selected')):
            pred['e_'+profile] = np.full(len(rows), .5) if j == 0 else .1+.8*expit(pred['z_all'])
            for scene in ORTHO_SCENES:
                fit = bundle['orthogonal'][profile][scene]
                for arm in ('m0', 'm1'):
                    pred[profile+'_'+scene+'_'+arm] = fit[arm].predict(x) if 'failure' not in fit else np.full(len(rows), np.nan)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **pred)
    meta = {'status': 'predictions_sealed_before_target_truth', 'target_ids_sha256': ids_hash(data.ids[rows]),
            'age_sha256': array_hash(ages), 'prediction_sha256': sha(cache), 'contains_target_Y0': False,
            'support': support, 'whole_target_n': len(rows)}
    write(receipt, meta)
    return pred, meta


def top_weights(scores, q):
    scores = np.asarray(scores)
    k = round(q*len(scores))
    if k <= 0 or not np.isfinite(scores).all(): raise ValueError('Unsupported zero-k or nonfinite ranking')
    chosen = np.zeros(len(scores))
    chosen[np.argsort(-scores, kind='stable')[:k]] = 1
    return chosen/k, k


def slope(tau, counterfactual, bins):
    ns, ds, counts = [], [], []
    for j in range(10):
        keep = bins == j
        ns.append(float(tau[keep].sum())); ds.append(float(counterfactual[keep].sum())); counts.append(int(keep.sum()))
    valid = bool(all(counts[j] > 0 and np.isfinite(ns[j]) and np.isfinite(ds[j]) and ds[j] > 0 for j in range(5)))
    coeff = np.arange(1., 6.)-3
    point = float(100*(np.asarray(ns[:5])/np.asarray(ds[:5]))@coeff/10) if valid else None
    return {'point_pp_per_bin': point, 'status': 'finite' if valid else 'unsupported_required_bin_or_denominator',
            'counts': counts, 'numerators': ns, 'denominators': ds}


def concentration(values, point):
    values = np.asarray(values)
    absolute = np.abs(values)
    total = absolute.sum()
    remove = point-values
    return {'n_involved': len(values), 'signed_sum': float(values.sum()), 'absolute_sum': float(total),
            'max_absolute': float(absolute.max()) if len(values) else None,
            'top1pct_absolute_share': float(np.sort(absolute)[-max(1, math.ceil(.01*len(values))):].sum()/total) if total else 0.,
            'fixed_contribution_removal_min': float(remove.min()) if len(values) else None,
            'fixed_contribution_removal_max': float(remove.max()) if len(values) else None}


def construction_terms(rows, matches, mt, residual, y0, w, n):
    target = np.bincount(rows, weights=w*(mt-y0), minlength=n)
    donor = np.bincount(matches.ravel(), weights=(w[:, None]*residual/matches.shape[1]).ravel(), minlength=n)
    return target, donor, target+donor


def sign(value):
    return 0 if abs(value) <= 1e-10 else (1 if value > 0 else -1)


def audit_matching(data, pred, seal, tag, seed_out):
    if not (seed_out/(tag+'-prediction-seal.json')).exists(): raise RuntimeError('Truth reveal without prediction seal')
    if tag == 'E' and not (seed_out/'Q-summary.json').exists(): raise RuntimeError('E truth before Q diagnostic commitment')
    keep = pred['retained_indices']
    rows, ages = pred['rows_all'][keep], pred['ages_all'][keep]
    y0 = data.remaining(rows, ages)  # First target-outcome lookup in this evaluator/audit track.
    out = {'tag': tag, 'target_n': len(rows), 'scope': 'retrospective matching target-cohort recovery; exact deterministic-injection truth',
           'prediction_sha256': seal['prediction_sha256'], 'support': seal['support'], 'families': {}, 'true_policy_values': {}}
    if not len(rows): out['status'] = 'unsupported_empty'; return out
    scores = {r: pred['score_'+r][keep] for r in RULES}
    if not all(np.isfinite(s).all() for s in scores.values()): out['status'] = 'unsupported_nonfinite_ranking'; return out
    edges = np.quantile(-scores['full_history'], np.arange(1, 10)/10)
    bins = np.searchsorted(edges, -scores['full_history'], side='right')
    weights = {q: {r: top_weights(scores[r], q)[0] for r in RULES} for q in BUDGETS}
    out['score_edges'] = edges.tolist()
    out['known_Y0'] = {'sum': float(y0.sum()), 'mean': float(y0.mean()), 'top1pct_share': float(np.sort(y0)[-max(1, math.ceil(.01*len(y0))):].sum()/y0.sum()) if y0.sum() else None}
    for scene in SCENES:
        tau = effect_fraction(scene, pred['z_all'][keep])*y0
        out['true_policy_values'][scene] = {}
        for q in BUDGETS:
            k = round(q*len(rows)); oracle = float(np.sort(tau)[-k:].sum()/k)
            out['true_policy_values'][scene][str(q)] = {r: {'true_mean_per_selected': float(w@tau),
                'oracle_mean_per_selected': oracle, 'true_oracle_regret': float(oracle-w@tau),
                'capture_fraction_of_true_oracle': float(w@tau/oracle) if oracle>0 else None} for r, w in weights[q].items()}
    for family in FAMILIES:
        mt, residual = pred['mt_'+family], pred['residual_'+family]
        r0 = mt+residual.mean(1)
        rec = {'counterfactual_calibration': scalar_metrics(y0, r0), 'raw_target_forecast_calibration': scalar_metrics(y0, mt),
               'negative_counterfactual_n': int((r0<0).sum()), 'nonfinite_counterfactual_n': int((~np.isfinite(r0)).sum()),
               'by_age': {}, 'by_month': {}, 'by_score_bin': {}, 'budgets': {}, 'scenarios': {}}
        out['families'][family] = rec
        if not np.isfinite(r0).all() or not np.isfinite(mt).all() or not np.isfinite(residual).all():
            rec['status'] = 'unsupported_nonfinite_correction'; continue
        rec['status'] = 'finite'
        b = r0-y0
        for lo, hi in ((8, 24), (24, 48), (48, 96), (96, 133)):
            mask = (ages>=lo)&(ages<hi); rec['by_age'][str(lo)+'_'+str(hi)] = scalar_metrics(y0[mask], r0[mask])
        months = data.created[rows].astype('datetime64[s]').astype('datetime64[M]').astype(str)
        for month in np.unique(months):
            mask = months == month; rec['by_month'][month] = scalar_metrics(y0[mask], r0[mask])
        for j in range(10): rec['by_score_bin'][str(j+1)] = scalar_metrics(y0[bins==j], r0[bins==j])
        involved = np.unique(np.r_[rows, pred['matches'].ravel()])
        for q in BUDGETS:
            rec['budgets'][str(q)] = {}
            for ref, other in PAIRS:
                w = weights[q][ref]-weights[q][other]
                bias = float(w@b)
                tt, dd, net = construction_terms(rows, pred['matches'], mt, residual, y0, w, len(data.ids))
                assert np.isclose(net.sum(), bias, rtol=1e-8, atol=1e-6)
                weeks, wi = np.unique(data.created[involved]//(7*86400), return_inverse=True)
                wc = np.bincount(wi, weights=net[involved], minlength=len(weeks))
                rec['budgets'][str(q)][ref+'-'+other] = {'construction_bias': bias,
                    'bias_over_mean_known_Y0': float(bias/y0.mean()) if y0.mean()>0 else None,
                    'policy_discordant_n': int(np.count_nonzero(w)),
                    'target_component': concentration(tt[involved], bias), 'donor_component': concentration(dd[involved], bias),
                    'actual_identity_net': concentration(net[involved], bias), 'creation_week_net': concentration(wc, bias)}
        for scene in SCENES:
            tau = effect_fraction(scene, pred['z_all'][keep])*y0
            y1 = y0-tau
            estimated = r0-y1
            assert np.allclose(estimated, tau+b, rtol=1e-9, atol=1e-7)
            truth_slope = slope(tau, y0, bins); estimated_slope = slope(estimated, r0, bins)
            if scene in ('null', 'constant') and truth_slope['point_pp_per_bin'] is not None:
                assert abs(truth_slope['point_pp_per_bin']) < 1e-9
            result = {'truth_ratio_gradient': truth_slope, 'estimated_ratio_gradient': estimated_slope, 'budgets': {}}
            for q in BUDGETS:
                result['budgets'][str(q)] = {}
                for ref, other in PAIRS:
                    w = weights[q][ref]-weights[q][other]
                    true, est = float(w@tau), float(w@estimated)
                    bias = rec['budgets'][str(q)][ref+'-'+other]['construction_bias']
                    assert np.isclose(est-true, bias, rtol=1e-8, atol=1e-6)
                    result['budgets'][str(q)][ref+'-'+other] = {'true_D': true, 'estimated_D': est, 'construction_bias': bias,
                        'absolute_error_to_true_gap': float(abs(bias)/abs(true)) if abs(true)>1e-10 else None,
                        'true_sign': sign(true), 'estimated_sign': sign(est),
                        'sign_agrees': sign(true)==sign(est), 'null_spurious_signed_gap': scene=='null' and sign(est)!=0}
            rec['scenarios'][scene] = result
    out['qualification_RMSE_order_no_model_selection'] = sorted([n for n in FAMILIES if out['families'][n].get('status')=='finite'],
        key=lambda n: out['families'][n]['counterfactual_calibration']['rmse'])
    return out


def benefit_scores(assignment, observed, propensity, m0, m1):
    a, e = np.asarray(assignment, float), np.asarray(propensity)
    ipw = (1-a)*observed/(1-e)-a*observed/e
    aipw = m0-m1+(1-a)*(observed-m0)/(1-e)-a*(observed-m1)/e
    return ipw, aipw


def wilson(success, n):
    p = success/n; zz = 1.959963984540054; d = 1+zz*zz/n
    mid = (p+zz*zz/(2*n))/d
    half = zz*np.sqrt(p*(1-p)/n+zz*zz/(4*n*n))/d
    return [float(mid-half), float(mid+half)]


def randomization_summary(estimates, truth, oracle_sd):
    valid = np.isfinite(estimates)
    rec = {'repetitions': len(estimates), 'invalid_repetitions': int((~valid).sum()), 'true_D': float(truth),
           'oracle_randomization_sd_not_observed_data_SE': float(oracle_sd)}
    if not valid.all(): rec['status'] = 'unsupported_nonfinite'; return rec
    error = estimates-truth; sd = float(estimates.std(ddof=1))
    rec.update(status='finite_assignment_audit', mean_estimate=float(estimates.mean()), mean_bias=float(error.mean()),
               MC_SE_mean_bias=sd/np.sqrt(len(estimates)), empirical_randomization_sd=sd, rmse=float(np.sqrt(np.mean(error**2))))
    if abs(truth)>1e-10:
        failures = int((estimates*truth < 0).sum())
        rec['point_sign_error'] = {'fraction': failures/len(estimates), 'MC_SE': float(np.sqrt(failures/len(estimates)*(1-failures/len(estimates))/len(estimates))),
                                  'wilson95_MC': wilson(failures, len(estimates))}
    else:
        rec['null_point_sign_fractions_not_typeI_error'] = {'positive': float((estimates>1e-10).mean()),
                                                         'negative': float((estimates<-1e-10).mean())}
    return rec


def audit_orthogonal(data, pred, bundle, index, seed_out):
    if not (seed_out/'Q-summary.json').exists(): raise RuntimeError('Whole-E truth before Q commitment')
    rows, ages = pred['rows_all'], pred['ages_all']
    y0 = data.remaining(rows, ages)
    result = {'scope': 'whole age-eligible E finite-cohort policy contrast BEFORE matching support exclusions; distinct from matching target-cohort recovery',
              'n': len(rows), 'assignment_repetitions': 200, 'nuisances_fixed_across_repetitions': True,
              'independent_N_training': bundle['orthogonal_training'], 'profiles': {}}
    if not len(rows): result['status'] = 'unsupported_empty'; return result
    keys, wcols = [], []
    for q in BUDGETS:
        ww = {r: top_weights(pred['score_'+r], q)[0] for r in RULES}
        for ref, other in PAIRS: keys.append((str(q), ref+'-'+other)); wcols.append(ww[ref]-ww[other])
    weights = np.column_stack(wcols)
    for j, profile in enumerate(('randomized', 'prefix_selected')):
        e = pred['e_'+profile]
        assert np.all((e>=.1)&(e<=.9))
        rng = np.random.default_rng(20261230+100*index+j)
        assignments = rng.random((200, len(rows))) < e
        result['profiles'][profile] = {'assignment_seed': 20261230+100*index+j, 'assignments_sha256': array_hash(assignments),
            'propensity_min': float(e.min()), 'propensity_max': float(e.max()), 'scenarios': {}}
        for scene in ORTHO_SCENES:
            rho = effect_fraction(scene, pred['z_all']); tau = rho*y0; y1 = y0-tau
            m0, m1 = pred[profile+'_'+scene+'_m0'], pred[profile+'_'+scene+'_m1']
            rec = {'m0_count_calibration': scalar_metrics(y0, m0), 'm1_count_calibration': scalar_metrics(y1, m1), 'budgets': {}}
            result['profiles'][profile]['scenarios'][scene] = rec
            if not np.isfinite(m0).all() or not np.isfinite(m1).all(): rec['status'] = 'unsupported_nonfinite_nuisance'; continue
            draws = {name: np.empty((200, len(keys))) for name in ('IPW', 'AIPW')}
            for r, a in enumerate(assignments):
                observed = np.where(a, y1, y0)
                ipw, aipw = benefit_scores(a, observed, e, m0, m1)
                draws['IPW'][r] = ipw@weights; draws['AIPW'][r] = aipw@weights
            true = tau@weights
            # Known-potential-outcome design variance is an oracle diagnostic only.
            diffs = {'IPW': -y1/e-y0/(1-e), 'AIPW': -(y1-m1)/e-(y0-m0)/(1-e)}
            for l, (q, pair) in enumerate(keys):
                rec['budgets'].setdefault(q, {})[pair] = {}
                for name in ('IPW', 'AIPW'):
                    variance = float(np.sum(weights[:, l]**2*e*(1-e)*diffs[name]**2))
                    rec['budgets'][q][pair][name] = randomization_summary(draws[name][:, l], true[l], np.sqrt(variance))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='store_true')
    args = ap.parse_args()
    if not args.run:
        print('No data loaded or fits started. Root-reviewed execution: --run'); return
    started = time.time()
    print('RECOVERY PID', os.getpid(), 'single_thread', flush=True)
    references = [Path(__file__), Path(__file__).with_name('test_research_recovery_v5.py'), PROTOCOL, PANEL,
                  ROOT/'artifact/code/x_experiment.py', ROOT/'artifact/code/x_effects.py', ROOT/'artifact/code/x_queue.py']
    binding = {'sources': {str(p): sha(p) for p in references}, 'environment': {'python': platform.python_version(),
               'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'threads': 1},
               'splits': list(SPLITS), 'target_age_seed': 20261133, 'ranking_age_seed': 20261134, 'nuisance_age_seed': 20261135}
    binding['signature'] = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    write(WORK/'binding.json', binding); write(OUT/'binding.json', binding)
    data = CompactPanel.load()
    ordered = np.argsort(data.ids, kind='stable')
    valid = (data.group=='untreated') & np.isfinite(data.flag_h) & (data.flag_h>=0) & (np.maximum(1, data.flag)<=143)
    pool = ordered[valid[ordered]]
    ages = fixed_target_ages(pool, data.flag, len(data.ids))
    write(OUT/'pool.json', {'n_source': len(data.ids), 'n_eligible_pool': len(pool), 'ids_sha256': ids_hash(data.ids[pool]),
        'negative_flag_untreated_excluded_n': int(((data.group=='untreated') & np.isfinite(data.flag_h) & (data.flag_h<0)).sum()),
        'late_or_invalid_untreated_excluded_n': int(((data.group=='untreated') & ~valid).sum()),
        'target_age_eligible_pool_n': int((ages[pool]>=0).sum()), 'compact_cumulative_dtype': str(data.cum.dtype),
        'compact_count_bytes': data.cum.nbytes, 'last_nonzero_dtype': str(data.last.dtype), 'last_nonzero_bytes': data.last.nbytes})
    summaries = {}
    for index, seed in enumerate(SPLITS):
        so, sw = OUT/str(seed), WORK/str(seed)
        done = so/'summary.json'
        if done.exists(): summaries[str(seed)] = json.loads(done.read_text()); continue
        role = split_roles(pool, seed)
        manifest = {'split_seed': seed, 'binding': binding['signature'], 'status': 'before_fit',
                    'roles': {n: {'n': len(r), 'ids_sha256': ids_hash(data.ids[r])} for n, r in role.items()},
                    'target_late_flag_exclusions': {t: int((ages[role[t]]<0).sum()) for t in ('Q', 'E')}}
        write(so/'roles-before-fit.json', manifest)
        bundle = fit_bundle(data, role, ages, index, so, sw)
        print('MODELS SEALED', seed, str(sw/'models.pkl'), 'seconds', round(time.time()-started, 2), flush=True)
        predictions, seals = {}, {}
        for tag in ('Q', 'E'):
            rr = role[tag][ages[role[tag]]>=0]
            rr = rr[np.argsort(data.ids[rr], kind='stable')]
            predictions[tag], seals[tag] = seal_predictions(data, bundle, role['D'], rr, ages[rr], tag, so, sw)
        q = audit_matching(data, predictions['Q'], seals['Q'], 'Q', so)
        write(so/'Q-summary.json', q)
        e = audit_matching(data, predictions['E'], seals['E'], 'E', so)
        write(so/'E-summary.json', e)
        ortho = audit_orthogonal(data, predictions['E'], bundle, index, so)
        write(so/'orthogonal-whole-E.json', ortho)
        summary = {'seed': seed, 'binding': binding['signature'], 'matching_Q_n': q['target_n'], 'matching_E_n': e['target_n'],
            'whole_E_orthogonal_n': ortho['n'], 'Q_RMSE_order_no_selection': q.get('qualification_RMSE_order_no_model_selection', []),
            'E_RMSE_order_no_selection': e.get('qualification_RMSE_order_no_model_selection', []),
            'families_all_retained': list(FAMILIES), 'all_scenarios_bias_identity_checked': True,
            'scope': 'retrospective role-split sensitivity; no real-note causal or nominal-CI claim'}
        write(done, summary); summaries[str(seed)] = summary
        print('COMPLETE SPLIT', seed, 'seconds', round(time.time()-started, 2), flush=True)
        del bundle, predictions, seals
    current = {str(p): sha(p) for p in references}
    assert current == binding['sources']
    write(OUT/'summary.json', {'splits': summaries, 'binding': binding['signature'], 'source_inputs_unchanged': True,
        'no_manuscript_or_original_result_mutation': True, 'orthogonal_target_distinct': True})
    peak_bytes = None
    if os.name == 'nt':
        import ctypes
        class MemoryCounters(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong)]+[(name, ctypes.c_size_t) for name in
                ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage',
                 'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        counters = MemoryCounters(); counters.cb = ctypes.sizeof(counters)
        kernel, api = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        api.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(MemoryCounters), ctypes.c_ulong]
        if api.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            peak_bytes = int(counters.PeakWorkingSetSize)
    write(OUT/('execution-'+str(os.getpid())+'.json'), {'pid': os.getpid(), 'wall_seconds': time.time()-started,
        'peak_working_set_bytes': peak_bytes, 'threads': 1, 'all_splits_complete': True})
    print('COMPLETE RECOVERY', round(time.time()-started, 2), flush=True)


if __name__ == '__main__': main()
