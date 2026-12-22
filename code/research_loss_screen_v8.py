"""Six-fit exploratory loss screen. No fitting without root-reviewed --run.

Writes only exclusive research-v8/loss-screen evidence. This does not run a queue,
claim an untouched holdout, or select a preferred seed/budget after evaluation.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import hashlib
import json
import pickle
import platform
import time
import traceback
from pathlib import Path

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_info, threadpool_limits
from core import CFG
from x_queue import SPLIT, learner
from research_recovery_v5 import CompactPanel
from research_queue_features_v6 import sampling, model_stats

CPU_LIMIT = threadpool_limits(limits=1)
HERE = Path(__file__).resolve().parent
ART = HERE.parent
SPACE = ART.parents[2]
PANEL = ART / 'data/processed/x_panel.npz'
OUT = ART / 'results/research-v8/loss-screen'
WORK = ART / 'work/research-v8/loss-screen'
PROTOCOL = SPACE / 'revision-work/EXECUTION-v8/LOSS-SCREEN-PROTOCOL.md'
SEEDS = (0, 1, 2)
BUDGETS = (.02, .05, .10, .20)
EVAL_BIN = 32
END = np.datetime64('2024-07-01').astype('datetime64[s]').astype(np.int64)
MODELS = ('log_squared', 'raw_poisson')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def ah(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): scalar(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scalar(v) for v in value]
    return value


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(scalar(value), stream, indent=2, allow_nan=False)
        stream.write('\n')


def masks(group, flags, created):
    """Eligibility never uses prefix/outcome counts; train completion is strict."""
    group, flags, created = map(np.asarray, (group, flags, created))
    first_complete = np.where(np.isfinite(flags), np.ceil(flags*4), 1000000)
    train = (group == 'untreated') & np.isfinite(flags) & (flags < 36) & (created + 36 * 3600 < SPLIT) & (first_complete <= 143)
    evaluation = (group == 'untreated') & np.isfinite(flags) & (flags <= 8) & (created >= SPLIT) & (created < END)
    return train, evaluation


def reduced(data, rows, ages):
    """Exactly original feature columns1/3, computed only from observed prefix."""
    rows, ages = np.asarray(rows), np.asarray(ages)
    if rows.shape != ages.shape or np.any((ages < 1) | (ages > 143)):
        raise ValueError('Rows and complete-prefix ages1..143 required')
    now = data.cum[rows, ages].astype(float)
    velocity = now - data.cum[rows, np.maximum(ages - 4, 0)].astype(float)
    if np.any(velocity < 0):
        raise ValueError('Negative observed prefix increment')
    return np.column_stack([np.log(ages / 4.), np.log1p(velocity)]), now, velocity


def model_and_target(seed, name, target):
    target = np.asarray(target)
    if not np.isfinite(target).all() or np.any(target < 0):
        raise ValueError('Finite nonnegative remaining-count targets required')
    if name == 'log_squared':
        return learner(seed, loss='squared_error'), np.log1p(target)
    if name == 'raw_poisson':
        if not np.any(target > 0):
            raise ValueError('Poisson target must have a positive sum')
        return learner(seed, loss='poisson'), target
    raise ValueError('Unreviewed model: ' + str(name))


def selected(scores, ids, q):
    scores, ids = np.asarray(scores), np.asarray(ids)
    if not len(scores) or scores.shape != ids.shape or not np.isfinite(scores).all():
        raise ValueError('Nonempty paired finite scores/IDs required')
    if not 0 < q <= 1 or len(np.unique(ids)) != len(ids):
        raise ValueError('Unique IDs and a budget in(0,1] required')
    k = max(1, round(q * len(scores)))
    return np.lexsort((ids, -scores))[:k]


def calibration(truth, prediction, take=None):
    y, p = np.asarray(truth, float), np.asarray(prediction, float)
    if take is not None:
        y, p = y[take], p[take]
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Calibration contains nonfinite values')
    total = float(y.sum())
    return {'n': len(y), 'true_sum': total, 'predicted_sum': float(p.sum()),
            'predicted_over_observed_sum': float(p.sum() / total) if total > 0 else None,
            'ratio_status': 'supported' if total > 0 else 'undefined_zero_truth_sum',
            'true_mean': float(y.mean()), 'predicted_mean': float(p.mean()),
            'mean_signed_error': float(np.mean(p-y)), 'mae': float(np.mean(np.abs(p-y))),
            'rmse': float(np.sqrt(np.mean((p-y)**2))), 'negative_prediction_n': int(np.sum(p < 0)),
            'no_prediction_clipping': True}


def metrics(truth, scores, ids, predicted_counts=None):
    y = np.asarray(truth, float)
    if not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError('Finite nonnegative observed future required')
    result = {'n': len(y), 'truth_sum': float(y.sum()), 'budgets': {}}
    if predicted_counts is not None:
        result['whole_cohort_calibration'] = calibration(y, predicted_counts)
    for q in BUDGETS:
        take = selected(scores, ids, q)
        oracle_take = selected(y, ids, q)
        got, oracle = float(y[take].sum()), float(y[oracle_take].sum())
        rec = {'K': len(take), 'selected_true_R_sum': got, 'selected_true_R_mean': got / len(take),
               'oracle_true_R_sum': oracle, 'oracle_true_R_mean': oracle / len(take),
               'fraction_of_same_budget_true_R_oracle': got / oracle if oracle > 0 else None,
               'normalizer_status': 'supported' if oracle > 0 else 'undefined_zero_oracle',
               'selected_ids_sha256': ah(np.asarray(ids)[take]),
               'threshold_score': float(np.min(np.asarray(scores)[take]))}
        threshold = rec['threshold_score']
        rec['threshold_tie_n'] = int(np.sum(np.asarray(scores) == threshold))
        rec['selected_threshold_tie_n'] = int(np.sum(np.asarray(scores)[take] == threshold))
        if predicted_counts is not None:
            rec['selected_tail_calibration'] = calibration(y, predicted_counts, take)
        result['budgets'][str(q)] = rec
    return result


def contrasts(left, right):
    out = {}
    for q in BUDGETS:
        a, b = left['budgets'][str(q)], right['budgets'][str(q)]
        av, bv = a['fraction_of_same_budget_true_R_oracle'], b['fraction_of_same_budget_true_R_oracle']
        out[str(q)] = {'selected_true_R_sum_difference': a['selected_true_R_sum'] - b['selected_true_R_sum'],
                       'selected_true_R_mean_difference': a['selected_true_R_mean'] - b['selected_true_R_mean'],
                       'oracle_value_difference_pp': 100 * (av-bv) if av is not None and bv is not None else None}
    return out


def gate(results):
    if len(results) != len(SEEDS) or any(results[str(seed)].get('status') != 'complete' for seed in SEEDS):
        return {'passed': False, 'reason': 'All six models must complete with finite valid outputs'}
    primary, guard, valid_counts = [], [], []
    for seed in SEEDS:
        r = results[str(seed)]
        d = r['paired']['raw_poisson-log_squared']
        primary.append(d['0.02']['oracle_value_difference_pp'])
        guard.append(d['0.1']['oracle_value_difference_pp'])
        valid_counts.append(all(r['models'][name]['metrics']['whole_cohort_calibration']['negative_prediction_n'] == 0 for name in MODELS))
    passed = all(x is not None and x > 0 for x in primary) and all(x is not None and x >= -1 for x in guard) and all(valid_counts)
    return {'passed': passed, 'poisson_minus_log_primary2_pp': primary, 'poisson_minus_log_guardrail10_pp': guard,
            'all_count_predictions_nonnegative': all(valid_counts),
            'meaning': 'Exploratory trigger for considering a separately reviewed factorial, not proof of5/5 or permission to launch stage2'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print('No data loaded and no fitting. Root-reviewed explicit --run required.')
        return
    if OUT.exists() or WORK.exists():
        raise RuntimeError('Preserve completed/interrupted evidence; use a new reviewed namespace')
    OUT.mkdir(parents=True)
    WORK.mkdir(parents=True)
    started = time.perf_counter()
    sources = [Path(__file__), HERE/'test_research_loss_screen_v8.py', PROTOCOL, PANEL,
               HERE/'core.py', HERE/'config.json', HERE/'x_queue.py', HERE/'x_experiment.py',
               HERE/'research_recovery_v5.py', HERE/'research_queue_features_v6.py',
               HERE/'acceptance_queue_v2.py', HERE/'research_queue_stress_v5.py']
    bindings = {str(p.relative_to(SPACE)): sha(p) for p in sources}
    manifest = {'status': 'before_any_new_fit', 'sources_inputs': bindings, 'seeds': SEEDS, 'budgets': BUDGETS,
                'models': MODELS, 'evaluation_bin': EVAL_BIN, 'strict_training_outcome_end_before_epoch': int(SPLIT),
                'data_cutoff_is_not_an_untouched_holdout': True, 'protocol_scope': 'exploratory retrospective fixed-age loss screen',
                'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
                                'sklearn': sklearn.__version__, 'thread_environment': {k: os.environ[k] for k in
                                ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')},
                                'threadpools': threadpool_info()},
                'new_models_planned': 6, 'no_queue_or_stage2_execution': True}
    save(OUT/'pre-fit-binding.json', manifest)
    data = CompactPanel.load()
    train_mask, eval_mask = masks(data.group, data.flag_h, data.created)
    tr, ev = np.flatnonzero(train_mask), np.flatnonzero(eval_mask)
    assert len(tr) == 80186, 'Strict age-eligible cohort changed; review before fitting'
    assert len(np.unique(data.ids[ev])) == len(ev) and len(ev) > 0
    assert not np.intersect1d(tr, ev).size
    ages_ev = np.full(len(ev), EVAL_BIN, dtype=int)
    xe, prefix, velocity = reduced(data, ev, ages_ev)
    ye = data.remaining(ev, ages_ev)
    ref_scores = {'velocity': velocity, 'velocity_horizon': velocity*28, 'size_so_far': prefix}
    references = {name: metrics(ye, scores, data.ids[ev]) for name, scores in ref_scores.items()}
    for q in BUDGETS:
        assert references['velocity']['budgets'][str(q)]['selected_ids_sha256'] == references['velocity_horizon']['budgets'][str(q)]['selected_ids_sha256']
    with (WORK/'evaluation.npz').open('xb') as stream:
        np.savez_compressed(stream, rows=ev, ids=data.ids[ev], ages=ages_ev, X=xe, true_R=ye, **ref_scores)
    strict_base = (data.group=='untreated') & np.isfinite(data.flag_h) & (data.flag_h<36) & (data.created+36*3600<SPLIT)
    assert int(strict_base.sum()) == 80255 and int(strict_base.sum())-len(tr) == 69
    cohort = {'training_posts': len(tr), 'strict_historical_base_before_late_flag_exclusion':int(strict_base.sum()),
              'late_flag_no_eligible_complete_prefix_excluded':int(strict_base.sum())-len(tr),
              'training_rows_sha256': ah(tr), 'training_ids_sha256': ah(data.ids[tr]),
              'training_negative_flags': int(np.sum(data.flag_h[tr] < 0)), 'training_latest_followup_epoch': int(np.max(data.created[tr]+36*3600)),
              'inherited_creation_only_posts': int(np.sum((data.group=='untreated') & np.isfinite(data.flag_h) & (data.flag_h<36) & (data.created<SPLIT))),
              'evaluation_posts': len(ev), 'evaluation_ids_sha256': ah(data.ids[ev]), 'evaluation_rows_sha256': ah(ev),
              'evaluation_created_min': str(np.datetime64(int(data.created[ev].min()), 's')),
              'evaluation_created_max': str(np.datetime64(int(data.created[ev].max()), 's')),
              'evaluation_latest_followup': str(np.datetime64(int(data.created[ev].max()+36*3600), 's')),
              'evaluation_negative_flags': int(np.sum(data.flag_h[ev]<0)), 'evaluation_zero_prefix': int(np.sum(prefix==0)),
              'evaluation_zero_future': int(np.sum(ye==0)), 'panel_followup_bins': data.cum.shape[1]-1,
              'completeness_scope': 'Source provides144quarter-hour bins per post; this is not independent audit of administrative collection censoring.',
              'evaluation_hashes': {n: ah(v) for n,v in [('features',xe),('true_R',ye),('velocity',velocity),('prefix',prefix)]}}
    save(OUT/'cohort-before-fit.json', cohort)
    save(OUT/'references-before-fit.json', references)
    results = {}
    for seed in SEEDS:
        rr, ages = sampling(tr, data.flag_h, seed)
        assert np.all(ages >= np.maximum(1, np.ceil(data.flag_h[rr]*4)))
        assert np.all(ages <= 143)
        x, _, _ = reduced(data, rr, ages)
        truth = data.remaining(rr, ages)
        assert np.isfinite(x).all() and np.isfinite(truth).all() and np.all(truth >= 0)
        with (WORK/f'training-seed-{seed}.npz').open('xb') as stream:
            np.savez_compressed(stream, rows=rr, ages=ages, X=x, true_R=truth)
        common = {'seed': seed, 'sampling_rng_seed': CFG['seed']+seed, 'n_training_rows': len(rr),
                  'array_hashes': {n:ah(v) for n,v in [('rows',rr),('ages',ages),('features',x),('true_R',truth)]},
                  'features': 'original columns1/3:log(age_hours),log1p(last_hour_reposts)',
                  'negative_flag_handling': 'Inherited age lower bound clipped to1..143; counts reported rather than removed.'}
        result = {'seed':seed, 'status':'complete', 'models':{}, 'paired':{}}
        for name in MODELS:
            model, target = model_and_target(seed,name,truth)
            before = {**common, 'model':name, 'params':model.get_params(deep=False), 'fit_target_sha256':ah(target),
                      'target':'log1p R' if name=='log_squared' else 'raw R', 'stage':'before_fit'}
            save(OUT/f'prefit-seed-{seed}-{name}.json',before)
            try:
                fit_start=time.perf_counter()
                model.fit(x,target)
                fit_seconds=time.perf_counter()-fit_start
                with (WORK/f'model-seed-{seed}-{name}.pkl').open('xb') as stream:
                    pickle.dump(model,stream)
                predict_start=time.perf_counter()
                score=model.predict(xe)
                prediction_seconds=time.perf_counter()-predict_start
                with np.errstate(over='ignore',invalid='ignore'):
                    count_prediction=np.expm1(score) if name=='log_squared' else score.copy()
                with (WORK/f'predictions-seed-{seed}-{name}.npz').open('xb') as stream:
                    np.savez_compressed(stream,ranking_score=score,count_prediction=count_prediction)
                finite=bool(np.isfinite(score).all() and np.isfinite(count_prediction).all())
                if not finite:
                    raise ValueError('Nonfinite prediction; raw arrays retained, no clipping')
                record={'status':'finite', 'fit_seconds':fit_seconds,'prediction_seconds':prediction_seconds,
                        'model_stats':model_stats(model), 'model_sha256':sha(WORK/f'model-seed-{seed}-{name}.pkl'),
                        'prediction_sha256':sha(WORK/f'predictions-seed-{seed}-{name}.npz'),
                        'negative_count_prediction_n':int(np.sum(count_prediction<0)),
                        'metrics':metrics(ye,score,data.ids[ev],count_prediction)}
                if record['negative_count_prediction_n']:
                    record['status']='finite_negative_count_predictions_no_clipping_review_required'
                    result['status']='review_required'
                result['models'][name]=record
                save(OUT/f'fitted-seed-{seed}-{name}.json',record)
                print(json.dumps({'event':'fit_complete','seed':seed,'model':name,'seconds':fit_seconds,'n_iter':model.n_iter_}),flush=True)
            except Exception as exc:
                failure={'status':'failed','exception':repr(exc),'traceback':traceback.format_exc(),'no_failure_clipping_or_seed_selection':True}
                result['models'][name]=failure
                result['status']='failed'
                save(OUT/f'failure-seed-{seed}-{name}.json',failure)
                print(json.dumps({'event':'fit_failed','seed':seed,'model':name,'exception':repr(exc)}),flush=True)
        if all('metrics' in result['models'][name] for name in MODELS):
            lm,pm=(result['models'][name]['metrics'] for name in MODELS)
            result['paired']['raw_poisson-log_squared']=contrasts(pm,lm)
            result['paired']['log_squared-velocity']=contrasts(lm,references['velocity'])
            result['paired']['raw_poisson-velocity']=contrasts(pm,references['velocity'])
        save(OUT/f'seed-{seed}.json',result)
        results[str(seed)]=result
    unchanged={name:sha(SPACE/name)==digest for name,digest in bindings.items()}
    assert all(unchanged.values())
    save(OUT/'summary.json',{'scope':'Exploratory retrospective fixed8h screen; not full dynamic queue, causal or untouched prospective validation',
                            'cohort':cohort,'references':references,'seeds':results,'stage_gate':gate(results),
                            'new_fits_planned':6,'fit_records_completed':sum('metrics' in r['models'][n] for r in results.values() for n in MODELS),
                            'all_sources_inputs_unchanged':True,'sources_inputs':bindings,'wall_seconds':time.perf_counter()-started,
                            'no_stage2_queue_or_manuscript_change':True,'no_seeds_budgets_or_failures_omitted':True})
    print('COMPLETE EXPLORATORY SCREEN',round(time.perf_counter()-started,3),flush=True)


if __name__=='__main__':
    main()
