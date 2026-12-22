"""Matched-training two-feature queue experiment; exclusive new evidence only."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,gc,hashlib,json,pickle,platform,time
from pathlib import Path
import joblib,numpy as np,scipy,sklearn
from threadpoolctl import threadpool_limits,threadpool_info
import acceptance_queue_v2 as q
from research_recovery_v5 import CompactPanel
import research_queue_stress_v5 as stress
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
LIMIT=threadpool_limits(limits=1)
ART=q.ART;SPACE=q.ROOT;OUT=ART/'results/research-v6/queue-features';WORK=ART/'work/research-v6/queue-features'
PROTOCOL=SPACE/'revision-work/EXECUTION-v6/QUEUE-PROTOCOL.md'
MIDRANK='followers_midrank_stress';POLICIES=('age_velocity','age_velocity_x_rho','velocity_horizon')
PAIRS=(('age_velocity','pred_remaining'),('age_velocity','velocity'),('age_velocity','velocity_horizon'),
       ('velocity_horizon','velocity'),('velocity_horizon','pred_remaining'),('age_velocity_x_rho','pred_remaining_x_rho'),
       ('pred_remaining','size_so_far'),('pred_remaining','pred_virality'),('age_velocity','pred_virality'),('age_velocity','pred_virality_pois_minus_N'),('age_velocity','hoarc'))
TIMING_BINS=(8,32,64,96,132);TIMING_N=10000
DENSE_CAPACITIES=(.08,.09,.11,.12)

def sha(p):return q.sha(p)
def ah(a):
    a=np.ascontiguousarray(a);return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()
def save(path,obj):q.write_json(path,obj)
def log(event,**fields):
    obj={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'event':event,**fields};print(json.dumps(obj),flush=True)
    with (WORK/'execution.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(obj)+'\n')
def sampling(rows,flag_h,seed):
    lo=np.repeat(np.clip(np.ceil(flag_h[rows]*4).astype(int),1,143),4)
    rr=np.repeat(rows,4);ages=lo+(np.random.default_rng(q.CFG['seed']+seed).random(len(rr))*(144-lo)).astype(int)
    return rr,ages
def reduced_features(cum,k):
    if not 1<=k<=143:raise ValueError('Only positive complete scoring bins1..143')
    vel=cum[:,k].astype(float)-cum[:,max(k-4,0)].astype(float)
    return np.column_stack([np.full(len(cum),np.log(k/4.)),np.log1p(vel)])
def horizon_scores(vel,k):return np.asarray(vel)*(144-np.asarray(k))/4.
def lastnz(cum):
    last=np.zeros(cum.shape,np.uint8)
    for k in range(1,145):last[:,k]=np.where(cum[:,k]>cum[:,k-1],k,last[:,k-1])
    return last
def scalar(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):scalar(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [scalar(v) for v in x]
    return x
def model_stats(model):
    trees=[p for stage in model._predictors for p in stage]
    return {'params':scalar(model.get_params(deep=False)),'n_iter':int(model.n_iter_),'n_features':int(model.n_features_in_),
            'tree_count':len(trees),'node_count':sum(len(p.nodes) for p in trees),'node_array_bytes':sum(p.nodes.nbytes for p in trees),
            'serialized_pickle_bytes':len(pickle.dumps(model))}
def setup():
    arch=json.loads((ART/'results/rerun-20261011/x_queue_raw.json').read_text())
    configs=[(r['variant'],r['capacity'],r['lag_h']) for r in arch['runs'] if r['seed']==0]
    assert len(configs)==20
    return configs+[(MIDRANK,c,0.) for c in (.02,.05,.1,.2,.5)]
def baseline(seed,variant,cap,lag):
    if variant==MIDRANK:
        p=ART/f'results/research-v5/stress/seed-{seed}-capacity-{cap:g}.json';a=json.loads(p.read_text());return a,[p]
    name=f'corrected_legacy_s{seed}_{variant}_c{cap:g}_l{lag:g}.json'
    p=q.OUT/'checkpoints'/name;a=json.loads(p.read_text());bpath=q.OUT/'checkpoints'/name.replace('_legacy_','_aligned_');b=json.loads(bpath.read_text())
    return {**a,'credit_mode':'aligned','weekly':{**a['weekly'],**b['weekly']},'monthly':{**a['monthly'],**b['monthly']},
            'mean_age_served_h':{**a['mean_age_served_h'],**b['mean_age_served_h']}},[p,bpath]
def bindings(configs):
    paths=[Path(__file__),PROTOCOL,q.HERE/'test_research_queue_features_v6.py',q.HERE/'x_queue.py',q.HERE/'x_experiment.py',q.HERE/'acceptance_queue_v2.py',
           q.HERE/'research_recovery_v5.py',q.HERE/'research_queue_stress_v5.py',q.HERE/'core.py',q.HERE/'config.json',Path(q.PROC)/'x_panel.npz',
           ART/'results/rerun-20261011/x_noted_cf_rerun.npz',q.WORK/'cache_binding.json',q.OUT/'population.json',q.OUT/'tuning.json',q.OUT/'reproduction.json',
           ART/'results/research-v5/stress/manifest.json']
    for seed in q.legacy.SEEDS:
        paths += [q.WORK/f'models_seed{seed}.joblib',q.WORK/f'scores_seed{seed}_corrected.npz']
        for variant,cap,lag in configs:paths += baseline(seed,variant,cap,lag)[1]
    return {str(p.relative_to(SPACE)):sha(p) for p in dict.fromkeys(paths)}
def timing(cum,fol,verified,model,full,old_scores,seed):
    cc=cum[:TIMING_N];ll=lastnz(cc);ff=np.log1p(fol[:TIMING_N]);vv=verified[:TIMING_N];records=[]
    for k in TIMING_BINS:
        fx=q.legacy.features(cc,ll,ff,vv,k);rx=reduced_features(cc,k)
        np.testing.assert_array_equal(rx,fx[:,[1,3]])
        np.testing.assert_array_equal(full.predict(fx).astype(np.float32),old_scores[:TIMING_N,k])
        for name,fn,fit in [('full11',lambda:q.legacy.features(cc,ll,ff,vv,k),full),('age_velocity',lambda:reduced_features(cc,k),model)]:
            xx=fn();fit.predict(xx) # warmup outside recorded repeats
            repeats=[]
            for _ in range(3):
                t=time.perf_counter();xx=fn();features=time.perf_counter()-t
                t=time.perf_counter();pred=fit.predict(xx);predict=time.perf_counter()-t
                assert np.isfinite(pred).all();repeats.append({'features_seconds':features,'predict_seconds':predict})
            records.append({'seed':seed,'bin':k,'model':name,'n':len(cc),'repeats':repeats,
                            'input_matrix_bytes':int(xx.nbytes),
                            'median_features_seconds':float(np.median([r['features_seconds'] for r in repeats])),
                            'median_predict_seconds':float(np.median([r['predict_seconds'] for r in repeats]))})
    return records
def range_rec(point,draws):
    valid=np.isfinite(draws)
    return {'point':float(point) if np.isfinite(point) else None,'conditional_week_range':np.percentile(draws,[2.5,97.5]).tolist() if valid.all() and np.isfinite(point) else None,
            'invalid_draws':int((~valid).sum()),'status':'supported' if valid.all() and np.isfinite(point) else 'unsupported'}
def aggregate(runs):
    rng=np.random.default_rng(20261160);cells=[]
    keys=list(dict.fromkeys((r['variant'],r['capacity'],r['lag_h']) for r in runs))
    for variant,cap,lag in keys:
        rr=[r for r in runs if (r['variant'],r['capacity'],r['lag_h'])==(variant,cap,lag)]
        names=list(rr[0]['weekly']);weeks={p:np.mean([r['weekly'][p] for r in rr if p in r['weekly']],axis=0) for p in names}
        W=len(weeks['greedy_oracle']);ix=rng.integers(0,W,(1000,W));gw=weeks['greedy_oracle'];gd=gw[ix].sum(1)
        cell={'variant':variant,'capacity':cap,'lag_h':lag,'n_weeks':W,'rules':{},'paired':{},'rho_knowledge':{'age_velocity':'not_used','age_velocity_x_rho':'stipulated_scenario_known'},
              'historical_archive_gate_failed':variant=='followers_stress'}
        for p,w in weeks.items():
            monthly={m:float(np.mean([r['monthly'][p][m] for r in rr if p in r['monthly']])) for m in rr[0]['monthly'][p]}
            if not np.isclose(sum(monthly.values()),w.sum(),rtol=1e-12,atol=1e-5):raise AssertionError('Month/week conservation failed')
            with np.errstate(divide='ignore',invalid='ignore'):d=w[ix].sum(1)/gd
            cell['rules'][p]={'total_value':float(w.sum()),'vs_greedy':range_rec(w.sum()/gw.sum(),d),'monthly':monthly,
                              'model_seed_totals':{str(r['seed']):float(sum(r['weekly'][p])) for r in rr if p in r['weekly']}}
        for a,b in PAIRS:
            wa,wb=weeks[a],weeks[b];delta=wa-wb
            with np.errstate(divide='ignore',invalid='ignore'):
                dn=delta[ix].sum(1)/gd;retained=wa[ix].sum(1)/wb[ix].sum(1)
            cell['paired'][a+'-'+b]={'absolute':range_rec(delta.sum(),delta[ix].sum(1)),
                'fraction_of_greedy':range_rec(delta.sum()/gw.sum(),dn),
                'value_ratio':range_rec(wa.sum()/wb.sum(),retained),
                'monthly_absolute':{m:cell['rules'][a]['monthly'][m]-cell['rules'][b]['monthly'][m] for m in cell['rules'][a]['monthly']}}
        cells.append(cell)
    return {'scope':'finite stipulated-effect corrected-path replay; fixed-model paired week sensitivity, not causal or nominal population CI','cells':cells,'draw_seed':20261160,'draws':1000}
def first_attained(knots,values,target):
    return next((float(k) for k,v in zip(knots,values) if v>=target),None)
def capacity_frontier(summary,dense):
    cc=sorted([c for c in summary['cells'] if c['variant']=='const' and c['lag_h']==0],key=lambda c:c['capacity'])
    target=next(c for c in cc if c['capacity']==.1)['rules']['pred_remaining']['total_value'];knots=[c['capacity'] for c in cc]
    out={'target':'frozen full remaining policy absolute value at10percent capacity,constant effect,lag0','target_value':target,'knots':knots,'rules':{},
         'scope':'first observed attaining knot only; coarse grid, no interpolation/equivalence/optimal required capacity'}
    for p in ('age_velocity','pred_remaining','velocity','velocity_horizon','size_so_far','pred_virality','pred_virality_pois_minus_N','hoarc'):
        vals=[c['rules'][p]['total_value'] for c in cc];out['rules'][p]={'values':vals,'first_attained_observed_capacity':first_attained(knots,vals,target)}
        if p in ('age_velocity','pred_remaining','velocity'):
            pairs=sorted(list(zip(knots,vals))+[(c['capacity'],c['rules'][p]['total_value']) for c in dense['cells']])
            kk,vv=zip(*pairs);out['rules'][p]['dense_observed_knots']=list(kk);out['rules'][p]['dense_observed_values']=list(vv)
            out['rules'][p]['first_attained_dense_observed_capacity']=first_attained(kk,vv,target)
    return out
def aggregate_dense(runs):
    rng=np.random.default_rng(20261161);out=[]
    for cap in DENSE_CAPACITIES:
        rr=[r for r in runs if r['capacity']==cap];ww={p:np.mean([r['weekly'][p] for r in rr if p in r['weekly']],axis=0) for p in ('pred_remaining','age_velocity','velocity')}
        n=len(ww['pred_remaining']);ix=rng.integers(0,n,(1000,n));cell={'capacity':cap,'variant':'const','lag_h':0,'rules':{},'paired':{}}
        for p,w in ww.items():cell['rules'][p]={'total_value':float(w.sum()),'weekly':w.tolist(),'model_seed_totals':{str(r['seed']):float(sum(r['weekly'][p])) for r in rr if p in r['weekly']}}
        for a,b in [('age_velocity','pred_remaining'),('age_velocity','velocity'),('pred_remaining','velocity')]:
            wa,wb=ww[a],ww[b]
            with np.errstate(divide='ignore',invalid='ignore'):ratio=wa[ix].sum(1)/wb[ix].sum(1)
            cell['paired'][a+'-'+b]={'absolute':range_rec((wa-wb).sum(),(wa-wb)[ix].sum(1)),'value_ratio':range_rec(wa.sum()/wb.sum(),ratio)}
        out.append(cell)
    return {'scope':'dense constant/lag0 observed capacity sensitivity, no greedy normalization or interpolation;10percent reused from main summary','draws':1000,'draw_seed':20261161,'cells':out}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',action='store_true');args=ap.parse_args()
    if not args.run:ap.error('Reviewed explicit --run required')
    if OUT.exists() or WORK.exists():raise RuntimeError('Preserve completed/interrupted evidence; choose new version')
    OUT.mkdir(parents=True);WORK.mkdir(parents=True);started=time.perf_counter();configs=setup();bound=bindings(configs)
    manifest={'sources_inputs':bound,'configs':configs,'seeds':q.legacy.SEEDS,'paired_contrasts':PAIRS,'threads_source_enforced':1,'threadpools':threadpool_info(),
              'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},
              'thread_environment':{key:os.environ[key] for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')},
              'new_models':3,'planned_schedules':205,'dense_capacities':DENSE_CAPACITIES,'original_archive_failed_checks':50,'no_manuscript_or_original_mutation':True}
    save(OUT/'pre-fit-binding.json',manifest);log('bound',configs=len(configs))
    data=CompactPanel.load();U=(data.group=='untreated')&np.isfinite(data.flag_h)&(data.flag_h<36);tr=np.flatnonzero(U&(data.created<q.legacy.SPLIT))
    assert len(tr)==81011
    zmeta=np.load(Path(q.PROC)/'x_panel.npz');median_fol=float(np.median(zmeta['followers'].astype(float)[U]));zmeta.close()
    train={'posts':len(tr),'post_rows_sha256':ah(tr),'post_ids_sha256':ah(data.ids[tr]),'negative_flag_posts':int((data.flag_h[tr]<0).sum()),
           'outcomes_crossing_creation_cutoff':int((data.created[tr]+36*3600>=q.legacy.SPLIT).sum()),'design':'inherited creation cutoff, not36h embargo','seeds':{}}
    for seed in q.legacy.SEEDS:
        rr,ages=sampling(tr,data.flag_h,seed);xx,_,_,_=data.prefix(rr,ages);target=data.remaining(rr,ages)
        info={'rows':len(rr),'rows_sha256':ah(rr),'age_sha256':ah(ages),'target_sha256':ah(target),'feature_sha256':ah(xx[:,[1,3]]),'target':'log1p(R_to_36h)',
              'rng_seed':q.CFG['seed']+seed,'learner_params':scalar(q.legacy.learner(seed).get_params(deep=False))}
        save(OUT/f'prefit-seed-{seed}.json',info)
        with (WORK/f'training-seed-{seed}.npz').open('xb') as f:np.savez_compressed(f,rows=rr,ages=ages,target=target)
        t=time.perf_counter();model=q.legacy.learner(seed).fit(xx[:,[1,3]],np.log1p(target));fitsec=time.perf_counter()-t
        with (WORK/f'model-seed-{seed}.pkl').open('xb') as f:pickle.dump(model,f)
        old=joblib.load(q.WORK/f'models_seed{seed}.joblib')['models']['R']
        info.update(fit_seconds=fitsec,new_model=model_stats(model),full_frozen_model=model_stats(old),model_bytes=(WORK/f'model-seed-{seed}.pkl').stat().st_size)
        save(OUT/f'fitted-seed-{seed}.json',info);train['seeds'][str(seed)]=info
        log('fit_complete',seed=seed,seconds=fitsec,n_iter=model.n_iter_)
        del xx,target,old,model
    save(OUT/'training.json',train);del data;gc.collect()
    population=stress.load_population();cum=population['cum'];created=population['created'];fol=population['fol'];ids=population['ids'];V=cum[:,-1]
    assert len(ids)==104545 and hashlib.sha256(ids.tobytes()).hexdigest()==json.loads((q.OUT/'population.json').read_text())['row_ids_sha256']
    arr_t=created+population['flag']*3600.;T0=int(np.floor(arr_t.min()/900)*900);arr_epoch=np.floor((arr_t-T0)/900).astype(int)
    n_epochs=int(np.ceil((created.max()+36*3600-T0)/900))+1;week=q.legacy.week_of(n_epochs)
    ml=(T0+(np.arange(n_epochs)+1)*900).astype('datetime64[s]').astype('datetime64[M]').astype(str);months,monthidx=np.unique(ml,return_inverse=True)
    firstage=(T0+(arr_epoch+1)*900-created)/900;firstk=np.floor(firstage).astype(int)
    save(OUT/'population.json',{'n':len(ids),'ids_sha256':ah(ids),'T0':T0,'n_epochs':n_epochs,'candidate_first_dispatch_bin0':int((firstk==0).sum()),
         'candidate_first_dispatch_negative_bin':int((firstk<0).sum()),'negative_flag_n':int((population['flag']<0).sum()),'n_replaced':12697,'median_follower_threshold':median_fol,
         'live_threadpools':threadpool_info(),'scorebin0':'reachable, frozen legacyzero','scorebin144':'unreachable if creditbin<144'})
    if (firstk<0).any():raise ValueError('Unexpected negative score age requires explicit design review')
    z=np.load(Path(q.PROC)/'x_panel.npz');verified=z['verified'].astype(float)[population['rows']];del z
    runs=[];dense_runs=[];timings=[];parity=[];schedules=0
    for seed in q.legacy.SEEDS:
        model=pickle.loads((WORK/f'model-seed-{seed}.pkl').read_bytes());full=joblib.load(q.WORK/f'models_seed{seed}.joblib')['models']['R']
        oldcache=np.load(q.WORK/f'scores_seed{seed}_corrected.npz');pR=oldcache['pR'];vel=oldcache['vel'];oldcache.close()
        timings.extend(timing(cum,fol,verified,model,full,pR,seed));table=np.zeros(cum.shape,np.float32);t=time.perf_counter()
        for k in range(1,144):table[:,k]=model.predict(reduced_features(cum,k))
        if not np.isfinite(table).all():raise ValueError('Nonfinite reduced scores')
        with (WORK/f'scores-seed-{seed}.npz').open('xb') as f:np.savez(f,age_velocity=table)
        log('scores_complete',seed=seed,seconds=time.perf_counter()-t)
        for variant,cap,lag_h in configs:
            old,_=baseline(seed,variant,cap,lag_h)
            if old['T0']!=T0 or old['n_epochs']!=n_epochs:raise AssertionError('Replay clock changed')
            if variant=='const':rho=np.full(len(cum),.461)
            elif variant=='followers_published':rho=np.where(fol<=median_fol,.692,.558)
            elif variant=='followers_stress':rho=.60-.50*(np.argsort(np.argsort(fol))+.5)/len(fol)
            elif variant==MIDRANK:rho=stress.rho_midrank(fol)
            else:raise ValueError(variant)
            if variant==MIDRANK:
                expected=json.loads((ART/'results/research-v5/stress/manifest.json').read_text())['assignment']['new_midrank_id_rho_sha256']
                assert stress.assignment_hash(ids,rho)==expected
            lag=int(round(lag_h*4));value=lambda i,k:rho[i]*(V[i]-cum[i,np.minimum(k,144)])
            newsc={'age_velocity':lambda i,k,e:table[i,k],'age_velocity_x_rho':lambda i,k,e:np.expm1(table[i,k])*rho[i],
                   'velocity_horizon':lambda i,k,e:horizon_scores(vel[i,k],k)}
            weekly={};monthly={};ages_out={};seconds={}
            for name in POLICIES:
                if name=='velocity_horizon' and seed!=0:continue
                t=time.perf_counter();per,age=q.legacy.simulate(newsc[name],value,arr_epoch,created,n_epochs,T0,cap*len(cum),lag,q.CFG['seed']+7)
                weekly[name]=np.bincount(week,weights=per,minlength=int(week.max()+1)).tolist()
                monthly[name]=dict(zip(months,np.bincount(monthidx,weights=per,minlength=len(months)).tolist()));ages_out[name]=float(age);seconds[name]=time.perf_counter()-t;schedules+=1
            if seed==0 and (variant,cap,lag_h)==('const',.1,0.):
                for name,scores in [('pred_remaining',pR),('velocity',vel)]:
                    per,_=q.legacy.simulate(lambda i,k,e:scores[i,k],value,arr_epoch,created,n_epochs,T0,cap*len(cum),lag,q.CFG['seed']+7)
                    w=np.bincount(week,weights=per,minlength=int(week.max()+1));np.testing.assert_allclose(w,old['weekly'][name],rtol=1e-10,atol=1e-5)
                    parity.append({'policy':name,'max_abs_week_difference':float(np.max(abs(w-np.asarray(old['weekly'][name]))))});schedules+=1
                save(OUT/'primary-parity.json',{'passed':True,'checks':parity})
            rec={**old,'variant':variant,'weekly':{**old['weekly'],**weekly},'monthly':{**old['monthly'],**monthly},
                 'mean_age_served_h':{**old['mean_age_served_h'],**ages_out},'new_policy_seconds':seconds,'baseline_reused_by_bound_inputs':True}
            save(OUT/f'seed-{seed}-{variant}-c{cap:g}-l{lag_h:g}.json',rec);runs.append(rec)
            log('cell_complete',seed=seed,variant=variant,capacity=cap,lag=lag_h,seconds=sum(seconds.values()))
        for cap in DENSE_CAPACITIES:
            rho=np.full(len(cum),.461);value=lambda i,k:rho[i]*(V[i]-cum[i,np.minimum(k,144)])
            dense_scores={'pred_remaining':lambda i,k,e:pR[i,k],'age_velocity':lambda i,k,e:table[i,k],'velocity':lambda i,k,e:vel[i,k]}
            weekly={};monthly={};seconds={}
            for name,sfn in dense_scores.items():
                if name=='velocity' and seed!=0:continue
                t=time.perf_counter();per,age=q.legacy.simulate(sfn,value,arr_epoch,created,n_epochs,T0,cap*len(cum),0,q.CFG['seed']+7)
                weekly[name]=np.bincount(week,weights=per,minlength=int(week.max()+1)).tolist();monthly[name]=dict(zip(months,np.bincount(monthidx,weights=per,minlength=len(months)).tolist()));seconds[name]=time.perf_counter()-t;schedules+=1
            rec={'capacity':cap,'seed':seed,'variant':'const','lag_h':0,'weekly':weekly,'monthly':monthly,'policy_seconds':seconds}
            save(OUT/f'dense-seed-{seed}-c{cap:g}.json',rec);dense_runs.append(rec);log('dense_complete',seed=seed,capacity=cap,seconds=sum(seconds.values()))
        del pR,vel,table,model,full;gc.collect()
    summary=aggregate(runs);summary.update(new_fitted_models=3,new_schedules=schedules,wall_seconds=time.perf_counter()-started,process_memory=stress.process_peak_memory(),
             all_source_inputs_unchanged=all(sha(SPACE/p)==h for p,h in bound.items()),old_archive_failed_checks_remain=50)
    assert schedules==205 and summary['all_source_inputs_unchanged']
    dense=aggregate_dense(dense_runs)
    save(OUT/'summary.json',summary);save(OUT/'dense-capacity-summary.json',dense);save(OUT/'capacity-frontier.json',capacity_frontier(summary,dense));save(OUT/'timing.json',{'n_fixed_posts':TIMING_N,'bins':TIMING_BINS,'warmups':1,'recorded_repeats':3,'records':timings,'threadpools':threadpool_info(),'scope':'fixed-machine matched-workload feature/prediction latency; input matrix bytes are not persistent deployment state; no deployment cost guarantee'})
    save(OUT/'output-hashes.json',{'files':{p.name:sha(p) for p in OUT.iterdir() if p.is_file()},'self_hash_not_included':True})
    log('complete',schedules=schedules,seconds=time.perf_counter()-started)
if __name__=='__main__':main()
