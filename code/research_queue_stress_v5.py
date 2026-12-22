"""New deterministic midrank follower-effect sensitivity; never repairs old gates.

Reuse frozen corrected-history score tables, rerun every affected policy value.
No model fitting, score-cache duplication, manuscript edits or old-output writes.
"""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import argparse,hashlib,json,platform,time
from pathlib import Path
import numpy as np
import scipy,sklearn
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits,threadpool_info
import acceptance_queue_v2 as q
LIMIT=threadpool_limits(limits=1)
OUT=q.ART/'results/research-v5/stress';WORK=q.ART/'work/research-v5/stress'
PROTOCOL=q.ROOT/'revision-work/EXECUTION-v5/STRESS-PROTOCOL.md'
CAPACITIES=(.02,.05,.10,.20,.50)
VARIANT='followers_midrank_stress'


def process_peak_memory():
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in
                ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        kernel=ctypes.WinDLL('kernel32',use_last_error=True);kernel.GetCurrentProcess.restype=wintypes.HANDLE
        api=ctypes.WinDLL('psapi',use_last_error=True);api.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        c=Counters();c.cb=ctypes.sizeof(c)
        if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(c),c.cb):raise OSError(ctypes.get_last_error())
        return {'peak_working_set_bytes':int(c.PeakWorkingSetSize),'working_set_bytes':int(c.WorkingSetSize),'source':'Windows GetProcessMemoryInfo process-lifetime peak'}
    import resource
    return {'peak_working_set_bytes':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if platform.system()=='Darwin' else 1024),'source':'getrusage'}


def rho_midrank(f):
    f=np.asarray(f,dtype=float)
    if len(f)==0 or not np.isfinite(f).all():raise ValueError('Unsupported empty/nonfinite follower field')
    return .60-.50*((rankdata(f,method='average')-.5)/len(f))


def assignment_hash(ids,rho):
    h=hashlib.sha256()
    for i in np.argsort(ids,kind='stable'):
        h.update((str(ids[i])+'\t'+float(rho[i]).hex()+'\n').encode())
    return h.hexdigest()


def score_factory(cum,tabs,rho,created,arr_t,T0,fol,beta,gamma,seed):
    # True alignment is explicit here, rather than a string equality on phase names.
    return q.scores_for(cum,tabs,rho,created,arr_t,T0,fol,beta,gamma,0,seed,aligned=True)


def log(event,**fields):
    x={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'event':event,**fields}
    print(json.dumps(x),flush=True)
    with (WORK/'execution.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(x)+'\n')


def load_population():
    z=np.load(Path(q.PROC)/'x_panel.npz');group=z['group'];flag=z['flag_h'];delay=z['delay_h'];created=z['created_s'].astype(np.int64)
    rows=np.flatnonzero(np.isfinite(flag)&(flag<36)&(created>=q.legacy.SPLIT)&((group=='untreated')|(group=='treated')))
    counts=z['counts'];cum=np.column_stack((np.zeros(len(rows)),np.cumsum(counts[rows],axis=1,dtype=float)));del counts
    cf=np.load(q.ART/'results/rerun-20261011/x_noted_cf_rerun.npz');cfrows=cf['rows'];kd=cf['k_display'];paths=cf['cf_cum']
    pos={int(r):j for j,r in enumerate(rows)};kdisp=np.full(len(rows),1000000,dtype=int);replaced=0
    for r,k,path in zip(cfrows,kd,paths):
        j=pos.get(int(r))
        if j is not None:cum[j]=path;kdisp[j]=k;replaced+=1
    treated=group[rows]=='treated';kdisp[treated&(delay[rows]*4>=144)]=1000000
    drop=treated&~np.isin(rows,cfrows)&(delay[rows]*4<144)
    if drop.any():rows,cum,kdisp,treated=rows[~drop],cum[~drop],kdisp[~drop],treated[~drop]
    if len(rows)!=104545 or replaced!=12697 or drop.sum()!=0:raise AssertionError('Original queue population changed')
    if not np.isfinite(cum).all() or np.min(np.diff(cum,axis=1)) < -1e-8:raise AssertionError('Invalid original corrected paths')
    return {'rows':rows,'cum':cum,'kdisp':kdisp,'treated':treated,'created':created[rows],
            'flag':flag[rows],'fol':z['followers'].astype(float)[rows],'ids':z['ids'][rows]}


def old_run(seed,cap):
    name=f'corrected_legacy_s{seed}_followers_stress_c{cap:g}_l0.json'
    p=q.OUT/'checkpoints'/name;a=json.loads(p.read_text())
    align=q.OUT/'checkpoints'/name.replace('_legacy_','_aligned_');b=json.loads(align.read_text())
    return {**a,'credit_mode':'aligned','weekly':{**a['weekly'],**b['weekly']},
            'old_local_baseline_sources':{str(p.relative_to(q.ROOT)):q.sha(p),str(align.relative_to(q.ROOT)):q.sha(align)}}


def paired_scenarios(newruns,oldruns):
    rng=np.random.default_rng(20261140);cells=[]
    for cap in CAPACITIES:
        new=[r for r in newruns if r['capacity']==cap];old=[r for r in oldruns if r['capacity']==cap]
        pols=list(new[0]['weekly']);a={p:np.mean([r['weekly'][p] for r in new if p in r['weekly']],axis=0) for p in pols}
        b={p:np.mean([r['weekly'][p] for r in old if p in r['weekly']],axis=0) for p in pols}
        W=len(a['greedy_oracle']);boots=rng.integers(0,W,(1000,W));ga=a['greedy_oracle'][boots].sum(1);gb=b['greedy_oracle'][boots].sum(1)
        bad=int(np.sum((ga<=0)|(gb<=0)|~np.isfinite(ga)|~np.isfinite(gb)))
        cell={'capacity':cap,'lag_h':0.,'invalid_denominator_draws':bad,'policies':{},'paired_normalized_gap_changes':{}}
        for p in pols:
            delta=a[p]-b[p];absolute=delta[boots].sum(1)
            norm=a[p][boots].sum(1)/ga-b[p][boots].sum(1)/gb if bad==0 else None
            cell['policies'][p]={'old_local_value':float(b[p].sum()),'new_value':float(a[p].sum()),'difference':float(delta.sum()),
                'paired_week_absolute_range':np.percentile(absolute,[2.5,97.5]).tolist(),
                'change_fraction_of_scenario_specific_greedy':float(a[p].sum()/a['greedy_oracle'].sum()-b[p].sum()/b['greedy_oracle'].sum()),
                'paired_week_normalized_range':np.percentile(norm,[2.5,97.5]).tolist() if norm is not None else None}
        for p in ('velocity','pred_virality_pois_minus_N','hoarc'):
            da=a['pred_remaining']-a[p];db=b['pred_remaining']-b[p]
            draws=da[boots].sum(1)/ga-db[boots].sum(1)/gb if bad==0 else None
            cell['paired_normalized_gap_changes']['pred_remaining-'+p]={'point':float(da.sum()/a['greedy_oracle'].sum()-db.sum()/b['greedy_oracle'].sum()),
                'paired_week_range':np.percentile(draws,[2.5,97.5]).tolist() if draws is not None else None}
        cells.append(cell)
    return {'scope':'Paired fixed-path/fixed-score scenario sensitivity versus local original-rho rerun, not archived equivalence or causal/truth bounds','cells':cells}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',action='store_true');args=ap.parse_args()
    if not args.run:ap.error('Explicit --run after root approval required')
    if OUT.exists() and any(OUT.iterdir()):raise FileExistsError('Preserve existing run; choose a new version')
    OUT.mkdir(parents=True,exist_ok=True);WORK.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    cache_files=[q.WORK/f'scores_seed{s}_corrected.npz' for s in q.legacy.SEEDS]
    required=[Path(__file__),q.HERE/'test_research_queue_stress_v5.py',PROTOCOL,q.HERE/'acceptance_queue_v2.py',q.HERE/'x_queue.py',q.HERE/'x_experiment.py',q.HERE/'core.py',q.HERE/'config.json',
              Path(q.PROC)/'x_panel.npz',q.ART/'results/rerun-20261011/x_noted_cf_rerun.npz',q.WORK/'cache_binding.json',q.OUT/'tuning.json',q.OUT/'population.json',q.OUT/'reproduction.json',
              q.ART/'results/acceptance-v2/queue-r2/run_manifest.json']+cache_files+[q.WORK/f'models_seed{s}.joblib' for s in q.legacy.SEEDS]
    hashes={str(p.relative_to(q.ROOT)):q.sha(p) for p in required}
    r2=json.loads((q.ART/'results/acceptance-v2/queue-r2/run_manifest.json').read_text())
    for p in cache_files:
        if hashes[str(p.relative_to(q.ROOT))]!=r2['private_original_score_cache_sha256'][str(p.relative_to(q.ROOT))]:raise RuntimeError('Frozen score-cache hash mismatch')
    tuning=json.loads((q.OUT/'tuning.json').read_text());gamma,beta=tuning['gamma'],tuning['beta']
    if (gamma,beta)!=(500,2.):raise AssertionError('Original tuning changed')
    population=load_population();cum=population['cum'];V=cum[:,-1];ids=population['ids'];fol=population['fol'];created=population['created'];kdisp=population['kdisp'];treated=population['treated']
    oldpop=json.loads((q.OUT/'population.json').read_text())
    if hashlib.sha256(ids.tobytes()).hexdigest()!=oldpop['row_ids_sha256']:raise AssertionError('Queue identity/order hash changed')
    rho=rho_midrank(fol);rho_old=.60-.50*(np.argsort(np.argsort(fol))+.5)/len(fol)
    if not (rho.min()>=.1 and rho.max()<=.6 and abs(rho.mean()-.35)<1e-14):raise AssertionError('Effect range/mean failed')
    assignment={'encoding':'sorted ID string TAB float64.hex newline','new_midrank_id_rho_sha256':assignment_hash(ids,rho),
                'original_nested_argsort_id_rho_sha256':assignment_hash(ids,rho_old),'n_changed_effect_assignments':int(np.sum(rho!=rho_old)),
                'maximum_absolute_effect_change':float(np.max(abs(rho-rho_old))),'effect_min':float(rho.min()),'effect_max':float(rho.max()),'effect_mean':float(rho.mean())}
    with (WORK/'rho_assignment.npz').open('xb') as f:np.savez_compressed(f,ids=ids,midrank_rho=rho,original_local_rho=rho_old)
    original_fail=json.loads((q.OUT/'reproduction.json').read_text())
    manifest={'source_input_hashes':hashes,'scenario':'NEW midrank follower stress; not old archive repair','assignment':assignment,
        'capacity_grid':CAPACITIES,'lag_h':0,'seeds':q.legacy.SEEDS,'policies':q.legacy.POLICIES,'static_seed_convention':'original static policies seed0 only; allfive learned rules seeds0/1/2; observed-note comparator seed0',
        'greedy_credit':'ceil(age)+lag','observed_credit':'original k_display+1','rho_formula':'.60-.50*((rankdata(f,method=average)-.5)/n)',
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'threads':1,'threadpools':threadpool_info()},
        'no_models_fit':True,'no_score_tables_created_or_duplicated':True,'original_archive_failed_checks_retained':original_fail['n_failed'],'archive_promotion_gate_remains_failed':True}
    q.write_json(OUT/'manifest.json',manifest);log('manifest_sealed',**assignment)
    arr_t=created+population['flag']*3600.;T0=int(np.floor(arr_t.min()/900)*900);arr_epoch=np.floor((arr_t-T0)/900).astype(int)
    ne=int(np.ceil((created.max()+36*3600-T0)/900))+1;week=q.legacy.week_of(ne)
    months=(T0+(np.arange(ne)+1)*900).astype('datetime64[s]').astype('datetime64[M]').astype(str);labels,mi=np.unique(months,return_inverse=True)
    flagbin=np.minimum(np.ceil(population['flag']*4).astype(int),144);total_after_flag=float((V-cum[np.arange(len(ids)),flagbin]).sum())
    newruns=[];oldruns=[]
    for seed,p in zip(q.legacy.SEEDS,cache_files):
        with np.load(p) as f:tabs=q.unflatten_tabs(dict(f))
        scores=score_factory(cum,tabs,rho,created,arr_t,T0,fol,beta,gamma,seed)
        value=lambda i,k:rho[i]*(V[i]-cum[i,np.minimum(k,144)])
        for cap in CAPACITIES:
            weekly={};monthly={};ages={};timings={}
            for policy in q.legacy.POLICIES:
                if seed!=0 and policy in q.legacy.STATIC:continue
                t=time.perf_counter();per,age=q.legacy.simulate(scores[policy],value,arr_epoch,created,ne,T0,cap*len(ids),0,q.CFG['seed']+7)
                weekly[policy]=np.bincount(week,weights=per,minlength=week.max()+1).tolist();monthly[policy]=dict(zip(labels,np.bincount(mi,weights=per).tolist()))
                ages[policy]=float(age);timings[policy]=time.perf_counter()-t
            if seed==0:
                re=np.floor((created+np.minimum(kdisp,144)*900-T0)/900).astype(int);ok=treated&(kdisp<144)&(re>=0)&(re<ne)
                rv=rho*(V-cum[np.arange(len(ids)),np.minimum(kdisp+1,144)])
                weekly['community_notes_observed']=np.bincount(week[re[ok]],weights=rv[ok],minlength=week.max()+1).tolist()
                monthly['community_notes_observed']=dict(zip(labels,np.bincount(mi[re[ok]],weights=rv[ok],minlength=len(labels)).tolist()))
            rec={'shape':'corrected','credit_mode':'aligned','seed':seed,'variant':VARIANT,'capacity':cap,'lag_h':0.,'weekly':weekly,'monthly':monthly,
                 'mean_age_served_h':ages,'total_after_flag':total_after_flag,'n_epochs':ne,'T0':T0,'policy_seconds':timings}
            old=old_run(seed,cap)
            if old['n_epochs']!=ne or old['T0']!=T0 or not np.isclose(old['total_after_flag'],total_after_flag,rtol=0,atol=1e-7):raise AssertionError('Old/new replay clocks/population differ')
            q.write_json(OUT/f'seed-{seed}-capacity-{cap:g}.json',rec);newruns.append(rec);oldruns.append(old)
            log('cell_complete',seed=seed,capacity=cap,policy_schedules=len(timings),seconds=sum(timings.values()))
        del scores,tabs
    summary=q.aggregate(newruns);summary.update(scenario='new deterministic midrank sensitivity',assignment=assignment,
        n_fitted_models=0,n_replayed_policy_schedules=sum(len(r['policy_seconds']) for r in newruns),n_observed_comparator_vectors=5,
        original_archive_failed_checks_retained=50,archive_promotion_gate_remains_failed=True,wall_seconds=time.perf_counter()-start,process_memory=process_peak_memory())
    q.write_json(OUT/'summary.json',summary);q.write_json(OUT/'paired_scenario_comparison.json',paired_scenarios(newruns,oldruns))
    q.write_json(OUT/'original_local_baseline_sources.json',{'sources':[r['old_local_baseline_sources'] for r in oldruns],
        'interpretation':'locally rerun original-rho scenario with actual aligned greedy; not claiming archived gx10 stress equivalence'})
    q.write_json(OUT/'validation.json',{'all_bound_sources_inputs_unchanged':all(q.sha(q.ROOT/p)==h for p,h in hashes.items()),
        'rho_assignment_private_sha256':q.sha(WORK/'rho_assignment.npz'),'prior_archive_gate_failed':original_fail['passed'] is False,
        'new_policy_schedules':summary['n_replayed_policy_schedules'],'observed_vectors':5})
    q.write_json(OUT/'output_hashes.json',{'files':{p.name:q.sha(p) for p in OUT.iterdir() if p.is_file()}})
    log('complete',wall_seconds=time.perf_counter()-start,old_archive_gate_unchanged=True,process_memory=process_peak_memory())


if __name__=='__main__':main()
