"""CPU-small empirical audit of FIXED-estimator contribution sensitivity.

This is not an implementation of a theorem-valid Abadie-Imbens/Otsu-Rai or RATE
procedure. No acquired data or historical result is read or overwritten.
Run --self-test first; --run writes resumable synthetic aggregate checkpoints.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

ROOT = Path(__file__).resolve().parents[2]
HANDOFF = ROOT.parents[1]
OUT = ROOT / 'artifact/results/acceptance-v2/inference'
PROTOCOL = HANDOFF / 'revision-work/V2-NEXT-EXPERIMENT-PROTOCOL.md'
SEED = 20261116
N_T, N_D, N_P, N_W, K = 600, 360, 240, 24, 20
Q = .1
A = np.array([.9, .6, .2])
R_SCORE = np.array([1., .5, .1])
V_SCORE = np.array([.9, .3, .65])
SCENARIOS = {
    'iid_oracle': dict(effect=.4, correction='oracle', week_sd=0., ar=0.),
    'within_week_oracle': dict(effect=.4, correction='oracle', week_sd=.35, ar=0.),
    'serial_week_oracle': dict(effect=.4, correction='oracle', week_sd=.35, ar=.7),
    'serial_week_misspecified': dict(effect=.4, correction='compressed_log', week_sd=.35, ar=.7),
    'iid_null': dict(effect=0., correction='oracle', week_sd=0., ar=0.),
    'serial_week_null': dict(effect=0., correction='oracle', week_sd=.35, ar=.7),
    'serial_week_misspecified_null': dict(effect=0., correction='compressed_log', week_sd=.35, ar=.7),
}
STAT_NAMES = ('treated_policy', 'placebo_policy', 'joint_policy', 'treated_ratio', 'placebo_ratio')
SOURCES = {
    'bootstrap_failure': 'https://economics.mit.edu/sites/default/files/publications/ON%20THE%20FAILURE%20OF%20THE%20BOOTSTRAP%20FOR.pdf',
    'bias_corrected_matching': 'https://economics.mit.edu/sites/default/files/publications/Bias-Corrected%20Matching%20Estimators%20for.pdf',
    'otsu_rai_author_working_paper': 'https://sticerd.lse.ac.uk/dps/em/em580.pdf',
    'otsu_rai_published': 'https://doi.org/10.1080/01621459.2016.1231613',
    'rate_published_author_manuscript': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC12002561/',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def order(score):
    return np.argsort(-score, kind='stable')


def policy_weight(x):
    n = len(x); q = round(Q * n); w = np.zeros(n)
    w[order(x @ R_SCORE)[:q]] += 1 / q
    w[order(x @ V_SCORE)[:q]] -= 1 / q
    return w


def build_design(seed, scenario):
    """All covariates, scores, matches and deterministic correction objects frozen.

    Weeks are balanced by construction. All simulated posts are flagged before
    decision; nearest neighbours must be within four creation weeks. Placebo
    targets are donor identities, with self-match excluded.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(N_T + N_D, 3))
    weeks = np.r_[np.arange(N_T) % N_W, np.arange(N_D) % N_W]
    targets = np.arange(N_T)
    donors = np.arange(N_T, N_T + N_D)
    placebo = rng.choice(donors, N_P, replace=False)
    mu0 = np.exp(3. + x @ A)
    mu_observed = mu0.copy(); mu_observed[targets] *= 1 - scenario['effect']
    mu = mu0.copy() if scenario['correction'] == 'oracle' else np.exp(3. + x @ np.array([.45, .15, 0.]))
    matches = {}
    for name, rows in [('treated', targets), ('placebo', placebo)]:
        distance = ((x[rows, None, :] - x[donors][None, :, :]) ** 2).sum(2)
        distance[np.abs(weeks[rows, None] - weeks[donors][None, :]) > 4] = np.inf
        distance[rows[:, None] == donors[None, :]] = np.inf
        mm = donors[np.argsort(distance, axis=1, kind='stable')[:, :K]]
        if not np.isfinite(np.take_along_axis(distance, np.argsort(distance, axis=1, kind='stable')[:, :K], axis=1)).all():
            raise AssertionError('Synthetic matching support failed')
        matches[name] = mm
    wt, wp = policy_weight(x[targets]), policy_weight(x[placebo])
    finite = np.array([wt @ (scenario['effect'] * mu0[targets]), 0., wt @ (scenario['effect'] * mu0[targets]), scenario['effect'], 0.])
    true_d = population_policy(scenario['effect'])
    population = np.array([true_d, 0., true_d, scenario['effect'], 0.])
    involved = np.unique(np.r_[targets, placebo, matches['treated'].ravel(), matches['placebo'].ravel()])
    reuse = np.bincount(np.r_[matches['treated'].ravel(), matches['placebo'].ravel()], minlength=len(x))
    return dict(x=x, weeks=weeks, targets=targets, donors=donors, placebo=placebo,
                matches=matches, mu0=mu0, observed_mean=mu_observed, correction=mu,
                weights={'treated': wt, 'placebo': wp}, finite_truth=finite,
                population_truth=population, involved=involved,
                max_donor_reuse=int(reuse.max()), unique_donors=int((reuse>0).sum()))


def population_policy(effect):
    """Analytic Gaussian/lognormal population top-q contrast, no MC truth error."""
    mean = np.exp(3. + .5 * (A @ A))
    zq = ndtri(1 - Q)
    values = [effect * mean * ndtr(A @ v / np.linalg.norm(v) - zq) / Q for v in (R_SCORE, V_SCORE)]
    return float(values[0] - values[1])


def draw_outcomes(design, scenario, rng):
    sigma, rho = scenario['week_sd'], scenario['ar']
    z = np.empty(N_W); z[0] = rng.normal()
    for w in range(1, N_W):
        z[w] = rho * z[w-1] + np.sqrt(1-rho*rho) * rng.normal()
    week_multiplier = np.exp(sigma*z - .5*sigma*sigma)
    individual = rng.gamma(.5, 2., size=len(design['x']))
    return rng.poisson(design['observed_mean'] * week_multiplier[design['weeks']] * individual).astype(float)


def contribution_statistics(design, y):
    """Identity-first exact linear forms for policy, effect sum, CF sum per group."""
    n = len(y); identity = np.zeros((n, 6)); row_contrib = {}
    for gi, name in enumerate(('treated', 'placebo')):
        rows = design['targets'] if name == 'treated' else design['placebo']
        mm = design['matches'][name]; w = design['weights'][name]
        mu = design['correction']; residual = y[mm] - mu[mm]
        cf = mu[rows] + residual.mean(1); delta = cf - y[rows]
        base = 3*gi
        # Columns: policy numerator, unweighted effect sum, CF denominator.
        np.add.at(identity[:, base], rows, w*(mu[rows]-y[rows]))
        np.add.at(identity[:, base+1], rows, mu[rows]-y[rows])
        np.add.at(identity[:, base+2], rows, mu[rows])
        for col, ww in [(base,w),(base+1,np.ones(len(rows))),(base+2,np.ones(len(rows)))]:
            np.add.at(identity[:, col], mm.ravel(), (residual*ww[:,None]/K).ravel())
        row_contrib[name] = np.column_stack([w*delta, delta, cf])
        direct = np.array([w@delta, delta.sum(), cf.sum()])
        if not np.allclose(identity[:,base:base+3].sum(0),direct,rtol=1e-10,atol=1e-7):
            raise AssertionError('Identity contribution reconstruction failed')
    by_week = np.zeros((N_W,6));np.add.at(by_week,design['weeks'],identity)
    return identity, by_week, row_contrib


def evaluated_statistics(values):
    a = np.atleast_2d(values)
    with np.errstate(divide='ignore',invalid='ignore'):
        stats = np.column_stack([a[:,0],a[:,3],a[:,0]-a[:,3],a[:,1]/a[:,2],a[:,4]/a[:,5]])
    valid = np.isfinite(stats);valid[:,3] &= a[:,2]>0;valid[:,4] &= a[:,5]>0
    return stats,valid


def summarize_interval(point, draws, valid):
    intervals = {}
    for k,name in enumerate(STAT_NAMES):
        bad = int((~valid[:,k]).sum())
        good_point = bool(np.isfinite(point[k]))
        qq = np.quantile(draws[:,k],[.025,.975]).tolist() if bad==0 and good_point else None
        intervals[name] = {'range':qq,'invalid_draw_fraction':bad/len(draws)}
    return intervals


def outcome_coefficients(design, name):
    rows = design['targets'] if name=='treated' else design['placebo']
    mm = design['matches'][name];w=design['weights'][name]
    coef=np.zeros(len(design['x']));np.add.at(coef,rows,-w)
    np.add.at(coef,mm.ravel(),np.repeat(w/K,K))
    return coef


def known_dgp_variance(design, scenario, coefficient):
    """Known covariance normal benchmark, NOT a feasible matching SE estimate."""
    mu=design['observed_mean'];sigma=scenario['week_sd'];rho=scenario['ar']
    individual_var = mu + mu*mu*np.exp(sigma*sigma)/.5
    weighted_mean=np.bincount(design['weeks'],weights=coefficient*mu,minlength=N_W)
    lag=np.abs(np.arange(N_W)[:,None]-np.arange(N_W)[None,:])
    covariance=np.expm1(sigma*sigma*np.power(rho,lag))
    return float(np.sum(coefficient*coefficient*individual_var)+weighted_mean@covariance@weighted_mean)


def interval_methods(design, scenario, y, rng, bootstrap):
    identity,week,rows=contribution_statistics(design,y)
    pts,pvalid=evaluated_statistics(identity.sum(0));point=pts[0]
    methods={}
    m=rng.multinomial(N_W,np.full(N_W,1/N_W),size=bootstrap)
    vals,valid=evaluated_statistics(m@week);valid &= pvalid
    methods['fixed_contribution_week_percentile']=summarize_interval(point,vals,valid)
    # Stratified identity multipliers preserve the same donor/placebo-target weight.
    mt=rng.multinomial(N_T,np.full(N_T,1/N_T),size=bootstrap)
    md=rng.multinomial(N_D,np.full(N_D,1/N_D),size=bootstrap)
    vals,valid=evaluated_statistics(mt@identity[:N_T]+md@identity[N_T:]);valid &= pvalid
    methods['fixed_contribution_iid_identity_percentile']=summarize_interval(point,vals,valid)
    # Deliberately inadequate comparator: target rows only, cached donor outcomes fixed.
    naive=[]
    for name in ('treated','placebo'):
        rr=rows[name];ix=rng.integers(0,len(rr),size=(bootstrap,len(rr)))
        naive.append(rr[ix].sum(1))
    vals,valid=evaluated_statistics(np.column_stack(naive));valid &= pvalid
    methods['target_only_naive_percentile']=summarize_interval(point,vals,valid)
    ca=outcome_coefficients(design,'treated');cb=outcome_coefficients(design,'placebo')
    oracle={}
    for j,(name,coefficient) in enumerate(zip(STAT_NAMES[:3],(ca,cb,ca-cb))):
        sd=np.sqrt(max(0,known_dgp_variance(design,scenario,coefficient)))
        oracle[name]={'range':[float(point[j]-1.95996398454*sd),float(point[j]+1.95996398454*sd)],'invalid_draw_fraction':0.}
    methods['known_DGP_variance_normal_benchmark']=oracle
    return point,methods


def mean_ci(values):
    a=np.asarray(values,float);m=float(a.mean());se=float(a.std(ddof=1)/np.sqrt(len(a))) if len(a)>1 else None
    return {'mean':m,'monte_carlo_se':se,'normal_mc_range':[m-1.96*se,m+1.96*se] if se is not None else None}


def proportion_ci(success,n):
    if not n:return {'estimate':None,'n':0,'monte_carlo_se':None,'wilson95':None}
    p=success/n;z=1.95996398454;den=1+z*z/n
    c=(p+z*z/(2*n))/den;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return {'estimate':p,'n':n,'monte_carlo_se':float(np.sqrt(p*(1-p)/n)),'wilson95':[c-h,c+h]}


def summarize_records(records,mode):
    output={}
    methods=records[0]['methods']
    for method,first in methods.items():
        output[method]={}
        for name in first:
            j=STAT_NAMES.index(name);valid=[r for r in records if r['methods'][method][name]['range'] is not None]
            widths=[r['methods'][method][name]['range'][1]-r['methods'][method][name]['range'][0] for r in valid]
            entry={'invalid_replicates':proportion_ci(len(records)-len(valid),len(records)),
                   'mean_invalid_draw_fraction':float(np.mean([r['methods'][method][name]['invalid_draw_fraction'] for r in records])),
                   'bias_to_finite_expected_effect':mean_ci([r['point'][j]-r['finite_truth'][j] for r in records]),
                   'mean_width_valid':mean_ci(widths) if widths else None}
            for target in ('finite_truth','population_truth'):
                if target=='population_truth' and mode=='fixed_design':continue
                successes=sum(r['methods'][method][name]['range'][0]<=r[target][j]<=r['methods'][method][name]['range'][1] for r in valid)
                entry['coverage_'+target+'_all_runs']=proportion_ci(successes,len(records))
                entry['coverage_'+target+'_valid_only']=proportion_ci(successes,len(valid))
                if target=='population_truth':entry['bias_to_population']=mean_ci([r['point'][j]-r[target][j] for r in records])
            output[method][name]=entry
    return output


def run_scenario(name, mode, repetitions, bootstrap, binding):
    sid=list(SCENARIOS).index(name);cfg=SCENARIOS[name]
    path=OUT/'checkpoints'/f'{name}__{mode}.json'
    settings={'binding':binding,'scenario':name,'mode':mode,'repetitions':repetitions,'bootstrap':bootstrap}
    records=[]
    if path.exists():
        prior=json.loads(path.read_text());
        if prior['settings']!=settings:raise RuntimeError('Checkpoint design/source differs; use a new output directory')
        records=prior['records']
    fixed=build_design(SEED+10000*sid,cfg)
    for i in range(len(records),repetitions):
        design=fixed if mode=='fixed_design' else build_design(SEED+1000000+10000*sid+i,cfg)
        rng=np.random.default_rng(SEED+2000000+10000*sid+i)
        y=draw_outcomes(design,cfg,rng);point,methods=interval_methods(design,cfg,y,rng,bootstrap)
        expected_cf=design['correction'][design['targets']]+(design['mu0'][design['matches']['treated']]-design['correction'][design['matches']['treated']]).mean(1)
        construction_bias=float(design['weights']['treated']@(expected_cf-design['mu0'][design['targets']]))
        records.append({'replicate':i,'point':point.tolist(),'finite_truth':design['finite_truth'].tolist(),
                        'population_truth':design['population_truth'].tolist(),'methods':methods,
                        'matching_construction_bias_treated_policy':construction_bias,
                        'max_donor_reuse':design['max_donor_reuse'],'unique_donors':design['unique_donors']})
        if (i+1)%25==0 or i+1==repetitions:
            save(path,{'settings':settings,'records':records})
            print(json.dumps({'scenario':name,'mode':mode,'completed':i+1,'total':repetitions}),flush=True)
    result={'scenario':name,'configuration':cfg,'mode':mode,'replicates':len(records),'bootstrap_draws':bootstrap,
            'mean_max_donor_reuse':float(np.mean([r['max_donor_reuse'] for r in records])),
            'matching_construction_bias_treated_policy':mean_ci([r['matching_construction_bias_treated_policy'] for r in records]),
            'statistics':summarize_records(records,mode)}
    save(OUT/f'{name}__{mode}.json',result)
    return result


def self_test():
    cfg=SCENARIOS['serial_week_oracle'];d=build_design(101,cfg)
    mean=d['observed_mean'];identity,_,_=contribution_statistics(d,mean)
    point,_=evaluated_statistics(identity.sum(0));np.testing.assert_allclose(point[0],d['finite_truth'],atol=1e-10)
    assert np.all(d['matches']['placebo']!=d['placebo'][:,None])
    c=outcome_coefficients(d,'treated')
    # Reuse/overlap influences outcome coefficients, not the number of matched slots.
    eps=np.zeros(len(mean));eps[d['matches']['treated'][0,0]]=7.
    changed=contribution_statistics(d,mean+eps)[0].sum(0)[0]-identity.sum(0)[0]
    np.testing.assert_allclose(changed,c@eps,atol=1e-10)
    # Verify the known DGP variance by direct covariance expansion on a tiny prefix.
    cc=c.copy();cc[8:]=0;mu=d['observed_mean'];sigma=cfg['week_sd'];rho=cfg['ar']
    ix=np.arange(8);lag=np.abs(d['weeks'][ix,None]-d['weeks'][None,ix])
    cov=np.outer(mu[ix],mu[ix])*np.expm1(sigma*sigma*np.power(rho,lag))
    cov[np.diag_indices(8)]+=mu[ix]+mu[ix]**2*np.exp(sigma*sigma)/.5
    np.testing.assert_allclose(known_dgp_variance(d,cfg,cc),cc[:8]@cov@cc[:8],atol=1e-8)
    # The population truth is exact; a large inexpensive independent draw is only a sanity check.
    rng=np.random.default_rng(102);x=rng.normal(size=(300000,3));w=policy_weight(x)
    mc=float(w@(.4*np.exp(3+x@A)));truth=population_policy(.4)
    assert abs(mc-truth)<1.5,(mc,truth)
    result={'passed':True,'tests':['direct expected-effect reconstruction','self exclusion','shared donor coefficient perturbation','known covariance formula','analytic population target sanity'],
            'population_truth':truth,'large_draw_sanity':mc,'cpu_threads':1}
    save(OUT/'self_test.json',result);print(json.dumps(result),flush=True)


def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--self-test',action='store_true');parser.add_argument('--run',action='store_true')
    parser.add_argument('--repetitions',type=int,default=200);parser.add_argument('--bootstrap',type=int,default=399)
    parser.add_argument('--output',type=Path,help='Separate output root for a smoke run; defaults to the inference aggregate directory.')
    parser.add_argument('--scenarios',nargs='+',choices=list(SCENARIOS),default=list(SCENARIOS))
    parser.add_argument('--modes',nargs='+',choices=['fixed_design','redrawn_design'],default=['fixed_design','redrawn_design']);args=parser.parse_args()
    if args.output is not None:OUT=args.output.resolve()
    if args.self_test:self_test()
    if not args.run:return
    binding={'script_sha256':digest(Path(__file__)),'protocol_sha256':digest(PROTOCOL),'seed':SEED,
             'dimensions':{'n_treated':N_T,'n_donors':N_D,'n_placebo':N_P,'weeks':N_W,'K':K,'q':Q},
             'individual_gamma_shape':.5,'log_mean_intercept':3.,'log_mean_coefficients':A.tolist(),
             'ranking_coefficients':R_SCORE.tolist(),'velocity_coefficients':V_SCORE.tolist()}
    start=time.time();all_results=[]
    save(OUT/'simulation_design.json',{'binding':binding,'scenarios':SCENARIOS,'sources':SOURCES,'estimands':{
        'fixed_design':'Expected benefit contrast for this fixed covariate/match/score cohort over repeated outcome shocks; not realized individual effects.',
        'redrawn_design':'Both finite-design expected benefit and exact Gaussian/lognormal population top-q benefit; matching and empirical ranks reconstructed across Monte Carlo datasets but held fixed within sensitivity draws.'},
        'scope':'Empirical failure-mode audit of conditional sensitivity procedures; no full-pipeline fitting or theorem-valid CI claim.',
        'methods':['fixed_contribution_week_percentile','fixed_contribution_iid_identity_percentile','target_only_naive_percentile','known_DGP_variance_normal_benchmark']})
    for name in args.scenarios:
        for mode in args.modes:all_results.append(run_scenario(name,mode,args.repetitions,args.bootstrap,binding))
    save(OUT/'simulation_summary.json',{'binding':binding,'results':all_results,'runtime_seconds':time.time()-start,
         'environment':{'python':platform.python_version(),'numpy':np.__version__,'threads':{k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}},
         'scope':'Synthetic empirical coverage only. Infeasible known-DGP benchmark is not a real-data inference method. No learned correction uncertainty simulated.'})
    print(json.dumps({'complete':True,'cells':len(all_results),'runtime_seconds':time.time()-start}),flush=True)


if __name__=='__main__':main()
