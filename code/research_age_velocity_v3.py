"""Exploratory reduced-feature ranking audit; no v2/paper mutations."""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import json,pickle,time,platform
from pathlib import Path
import numpy as np
import sklearn
from core import PROC
from x_experiment import Panel
from x_queue import learner,_ts
from acceptance_effects_v2 import age_rows,roles,selection,ids_hash,sha,write
from revision_joint import block_contributions,range_summary
ROOT=Path(__file__).resolve().parents[2];HANDOFF=ROOT.parents[1]
BASE=ROOT/'artifact/results/acceptance-v2/effects'
PAIR=ROOT/'artifact/work/acceptance-v2/effects-r3'
OUT=ROOT/'artifact/results/research-v3/age_velocity'
WORK=ROOT/'artifact/work/research-v3/age_velocity'
PROTOCOL=HANDOFF/'revision-work/RESEARCH-PILOT-PROTOCOL-20261106.md'
RULES=('velocity','velocity_times_horizon','age_only','age_velocity','full_history')

def scores(p,models,rows,ages):
    x,_,vel,_=p.at(rows,ages)
    return {'velocity':vel,'velocity_times_horizon':vel*(36-ages/4.),
            'age_only':models['age_only'].predict(x[:,[1]]),
            'age_velocity':models['age_velocity'].predict(x[:,[1,3]]),
            'full_history':models['full_history'].predict(x)}

def known_comparison(y,sc,rows,blocks,draws,nblocks):
    result={'n_decision_rows':len(rows),'n_unique_posts':len(np.unique(rows)),'total_known_remaining':float(y.sum()),'budgets':{}}
    for q in (.05,.1,.2):
        weights={};records={}
        k=round(q*len(y));oracle=np.sort(y)[-k:].sum()
        for name in RULES:
            a,_=selection(sc[name],q);weights[name]=a/k
            total=float(a@y)
            records[name]={'selected_count':k,'mean_remaining_per_selected':total/k,
                'share_of_known_R':total/y.sum() if y.sum()>0 else None,'fraction_of_oracle':total/oracle if oracle>0 else None,
                'threshold_tie_n':int(np.count_nonzero(sc[name]==np.sort(sc[name])[-k])),
                'selected_from_threshold_tie_n':int(np.count_nonzero((sc[name]==np.sort(sc[name])[-k])&(a>0)))}
        comparisons={}
        for reference,other in [('full_history',r) for r in RULES if r!='full_history']+[('age_velocity','velocity')]:
            w=weights[reference]-weights[other]
            byweek=np.bincount(blocks[rows],weights=w*y,minlength=nblocks)
            comparisons[reference+'-'+other]=range_summary(w@y,draws@byweek)
            comparisons[reference+'-'+other].update(symmetric_difference=int(np.count_nonzero(w)),
                reference_only_n=int(np.count_nonzero(w>0)),other_only_n=int(np.count_nonzero(w<0)))
        result['budgets'][str(q)]={'rules':records,'paired':comparisons}
    return result

def treated_comparison(p,pairs,sc,blocks,nblocks,draws):
    rr,mm=pairs['treated_rows'],pairs['treated_matches'];obs=pairs['treated_observed'];out={}
    for model in ('log_gbm','linear','poisson'):
        mt,res=pairs['treated_'+model+'_mt'],pairs['treated_'+model+'_residual']
        delta=mt+res.mean(1)-obs;out[model]={}
        for q in (.05,.1,.2):
            k=round(q*len(rr));a={r:selection(sc[r],q)[0]/k for r in RULES}
            record={}
            for ref,other in [('full_history',r) for r in RULES if r!='full_history']+[('age_velocity','velocity')]:
                w=a[ref]-a[other]
                num,_=block_contributions(rr,mm,mt-obs,mt,res,w[:,None],blocks,nblocks)
                assert np.isclose(num.sum(),w@delta,rtol=1e-9,atol=1e-6)
                record[ref+'-'+other]=range_summary(w@delta,draws@num[:,0])
            out[model][str(q)]=record
    return out

def main():
    t0=time.time()
    if OUT.exists():raise RuntimeError('Preserve existing research pilot namespace; version a fresh experiment')
    OUT.mkdir(parents=True);WORK.mkdir(parents=True,exist_ok=False)
    p=Panel();z=np.load(Path(PROC)/'x_panel.npz');p.flag_h=z['flag_h']
    ids=z['ids'];created=z['created_s'].astype(np.int64)
    flag=np.where(np.isfinite(p.flag_h),np.ceil(p.flag_h*4),1000000).astype(int)
    order=np.argsort(ids,kind='stable');hist=order[(p.group[order]=='untreated')&(p.flag_h[order]<36)&(flag[order]<=143)&(created[order]+36*3600<_ts('2024-01-01'))]
    rank,correction,validation=roles(hist,20261106)
    old= json.loads((BASE/'roles-20261106.json').read_text())
    assert [ids_hash(ids[r]) for r in (rank,correction,validation)]==old['id_hashes']
    modelpath=PAIR/'models-20261106.pkl';pairpath=PAIR/'primary_pairs.npz'
    sources=[Path(__file__),PROTOCOL,modelpath,pairpath,Path(PROC)/'x_panel.npz',ROOT/'artifact/code/acceptance_effects_v2.py',ROOT/'artifact/code/x_experiment.py',ROOT/'artifact/code/x_queue.py',ROOT/'artifact/code/revision_joint.py',ROOT/'artifact/code/core.py',ROOT/'artifact/code/config.json']
    manifest={'stage':'before_fit','role_hashes':old['id_hashes'],'role_counts':list(map(len,(rank,correction,validation))),
        'source_hashes':{str(s):sha(s) for s in sources},'model_seed':1,'age_seeds':[20261109,20261108],
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'OpenMP':2,'BLAS':1},
        'scope':'Exploratory frozen-source pilot; known untreated R primary; observational contrasts secondary; no tuning on effects.'}
    write(OUT/'manifest.json',manifest)
    fitted=pickle.loads(modelpath.read_bytes());rr,kk=age_rows(rank,flag,20261109);x,_,_,y=p.at(rr,kk)
    models={'full_history':fitted['rank'],'age_only':learner(1).fit(x[:,[1]],np.log1p(y)),
            'age_velocity':learner(1).fit(x[:,[1,3]],np.log1p(y))}
    (WORK/'models.pkl').write_bytes(pickle.dumps(models))
    pairs=np.load(pairpath);_,blocks=np.unique(created//(7*86400),return_inverse=True);nblocks=int(blocks.max()+1)
    def week_draws(rows,seed):
        active=np.unique(blocks[rows]);rng=np.random.default_rng(seed);draws=np.zeros((2000,nblocks))
        for i in range(2000):draws[i,active]=np.bincount(rng.integers(0,len(active),len(active)),minlength=len(active))
        return draws
    vr,vk=age_rows(validation,flag,20261108);vo=np.argsort(ids[vr],kind='stable');vr,vk=vr[vo],vk[vo]
    vy=p.at(vr,vk)[3]
    val=known_comparison(vy,scores(p,models,vr,vk),vr,blocks,week_draws(vr,20261121),nblocks)
    pr,pk=pairs['placebo_rows'],pairs['placebo_ages'];ps=scores(p,models,pr,pk)
    known=known_comparison(pairs['placebo_observed'],ps,pr,blocks,week_draws(pr,20261120),nblocks)
    tr,tk=pairs['treated_rows'],pairs['treated_ages'];ts=scores(p,models,tr,tk)
    np.testing.assert_allclose(ts['full_history'],pairs['treated_rank'],rtol=0,atol=0)
    np.testing.assert_allclose(ps['full_history'],pairs['placebo_rank'],rtol=0,atol=0)
    effect=treated_comparison(p,pairs,ts,blocks,nblocks,week_draws(np.r_[tr,pairs['treated_matches'].ravel()],20261122))
    write(OUT/'summary.json',{'scope':manifest['scope'],'rules':list(RULES),'known_untreated':known,'historical_validation':val,
        'treated_estimated_effect_secondary':effect,'conditional_range':'2000 shared creation-week multinomial fixed-fits/fixed-ranks; not nominal population CI',
        'wall_seconds':time.time()-t0,'new_models_fitted':2,'frozen_full_model_reproduced_exactly':True})
    np.savez_compressed(WORK/'scores.npz',**{'treated_'+k:v for k,v in ts.items()},**{'placebo_'+k:v for k,v in ps.items()})
    print(json.dumps({'complete':True,'wall_seconds':time.time()-t0,'new_reduced_models':2,'full_model_refit':False}))

if __name__=='__main__':main()
