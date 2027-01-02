"""Frozen six-seed forecast-information study. Append-only research-v5 outputs."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import json,pickle,time,hashlib,platform
from pathlib import Path
import numpy as np
import sklearn
from core import PROC
from x_experiment import Panel
from x_queue import learner,_ts
from acceptance_effects_v2 import age_rows,roles,selection,ids_hash,sha,write,predict
from revision_joint import range_summary,block_contributions
from threadpoolctl import threadpool_limits,threadpool_info
import scipy
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
CPU_LIMIT=threadpool_limits(limits=1)
ROOT=Path(__file__).resolve().parents[2];HANDOFF=ROOT.parents[1]
BASE=ROOT/'artifact/results/acceptance-v2/effects';OLD=ROOT/'artifact/work/acceptance-v2/effects-r3'
OUT=ROOT/'artifact/results/research-v5/forecasts';WORK=ROOT/'artifact/work/research-v5/forecasts'
SEEDS=(20261106,20261111,20261112,20261113,20261114,20261115)
RULES=('velocity','velocity_times_horizon','age_only','age_velocity','age_velocity_acceleration','full_history')
PAIRS=(('full_history','velocity'),('full_history','velocity_times_horizon'),('full_history','age_only'),
       ('full_history','age_velocity'),('full_history','age_velocity_acceleration'),('age_velocity','velocity'),('age_velocity_acceleration','age_velocity'))
FEATURE_COLUMNS={'age_only':[1],'age_velocity':[1,3]}

def extra_features(p,rows,k):
    x,_,vel,y=p.at(rows,k)
    last15=p.cum0[rows,k]-p.cum0[rows,np.maximum(k-1,0)]
    previous=np.maximum(vel-last15,0)/3
    acceleration=np.log1p(last15)-np.log1p(previous)
    return x,vel,y,np.column_stack([x[:,1],x[:,3],acceleration])

def rank_scores(p,models,rows,k):
    x,vel,y,xa=extra_features(p,rows,k)
    scores={'velocity':vel,'velocity_times_horizon':vel*(36-k/4),'full_history':models['full_history'].predict(x),
            'age_velocity_acceleration':models['age_velocity_acceleration'].predict(xa)}
    scores.update({name:models[name].predict(x[:,cols]) for name,cols in FEATURE_COLUMNS.items()})
    if not all(np.isfinite(v).all() for v in scores.values()):raise RuntimeError('Unsupported nonfinite ranking')
    return scores,y

def occupied_draws(rows,blocks,nblocks,seed):
    active=np.unique(blocks[rows]);rng=np.random.default_rng(seed);draws=np.zeros((2000,nblocks))
    for j in range(len(draws)):draws[j,active]=np.bincount(rng.integers(0,len(active),len(active)),minlength=len(active))
    return draws

def concentration(c,point):
    a=np.abs(c);n=max(1,int(np.ceil(.01*len(c))))
    return {'occupied_n':len(c),'max_absolute':float(a.max()) if len(a) else None,'top1pct_absolute_share':float(np.sort(a)[-n:].sum()/a.sum()) if a.sum() else 0.,
            'fixed_contribution_removal_range':[float(np.min(point-c)),float(np.max(point-c))] if len(c) else None,
            'removal_sign_changes':int(np.sum((point-c)*point<0))}

def known(y,sc,rows,created,blocks,nblocks,draws):
    months=created[rows].astype('datetime64[s]').astype('datetime64[M]').astype(str)
    out={'n_decision_rows':len(rows),'unique_posts':len(np.unique(rows)),'known_R_sum':float(y.sum()),'budgets':{}}
    for q in (.05,.1,.2):
        k=round(q*len(rows));oracle=np.sort(y)[-k:].sum();a={r:selection(sc[r],q)[0] for r in RULES};result={'rules':{},'paired':{}}
        for r in RULES:
            total=float(a[r]@y);cut=np.sort(sc[r])[-k]
            result['rules'][r]={'k':k,'mean_R_per_selected':total/k,'capture':total/y.sum() if y.sum()>0 else None,
                'fraction_of_oracle':total/oracle if oracle>0 else None,'threshold_tie_n':int(np.sum(sc[r]==cut)),
                'selected_threshold_tie_n':int(np.sum((sc[r]==cut)&(a[r]>0)))}
        for ref,other in PAIRS:
            w=(a[ref]-a[other])/k;c=w*y;byweek=np.bincount(blocks[rows],weights=c,minlength=nblocks)
            point=float(c.sum());rec=range_summary(point,draws@byweek)
            rec['swaps_each_side']=int(np.count_nonzero(w>0));rec['monthly']={}
            for m in np.unique(months):
                keep=months==m;km=round(q*int(keep.sum()))
                ma=selection(sc[ref][keep],q)[0];mb=selection(sc[other][keep],q)[0]
                rec['monthly'][m]={'n':int(keep.sum()),'global_selection_contribution':float(c[keep].sum()),'within_month_k':km,
                    'within_month_reranked_difference':float((ma-mb)@y[keep]/km) if km else None}
            assert np.isclose(sum(v['global_selection_contribution'] for v in rec['monthly'].values()),point)
            actual,inv=np.unique(rows,return_inverse=True);ci=np.bincount(inv,weights=c,minlength=len(actual))
            rec['identity_leverage']=concentration(ci,point);rec['week_leverage']=concentration(byweek[np.unique(blocks[rows])],point)
            result['paired'][ref+'-'+other]=rec
        gap=result['paired']['full_history-velocity']['point'];small=result['paired']['age_velocity-velocity']['point']
        result['age_velocity_fraction_of_full_gain_point']=small/gap if gap>0 else None
        result['gain_fraction_is_not_equivalence_or_confidence']=True;out['budgets'][str(q)]=result
    return out

def correction_arrays(p,fitted,pairs,name):
    rows,ages,mm=pairs['treated_rows'],pairs['treated_ages'],pairs['treated_matches'];mt=predict(p,fitted,name,rows,ages);md=np.empty(mm.shape)
    for k in np.unique(ages):
        ix=np.flatnonzero(ages==k);uniq,inv=np.unique(mm[ix].ravel(),return_inverse=True)
        md[ix]=predict(p,fitted,name,uniq,np.full(len(uniq),k))[inv].reshape(len(ix),20)
    residual=p.V[mm]-p.cum0[mm,ages[:,None]]-md
    return mt,residual

def estimated(p,fitted,pairs,sc,blocks,nblocks,draws):
    rows,mm,obs=pairs['treated_rows'],pairs['treated_matches'],pairs['treated_observed'];out={}
    for name in ('log_gbm','linear','poisson'):
        mt,res=correction_arrays(p,fitted,pairs,name);delta=mt+res.mean(1)-obs
        if not np.isfinite(delta).all():out[name]={'status':'unsupported_nonfinite'};continue
        out[name]={}
        for q in (.05,.1,.2):
            k=round(q*len(rows));a={r:selection(sc[r],q)[0] for r in RULES};records={}
            for ref,other in PAIRS:
                w=(a[ref]-a[other])/k;num,_=block_contributions(rows,mm,mt-obs,mt,res,w[:,None],blocks,nblocks)
                point=float(w@delta);assert np.isclose(num.sum(),point,rtol=1e-9,atol=1e-6)
                records[ref+'-'+other]=range_summary(point,draws@num[:,0])
            out[name][str(q)]=records
    return out

def main():
    start=time.time();OUT.mkdir(parents=True,exist_ok=True);WORK.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),HANDOFF/'EXECUTION-PLAN-v5.md',Path(PROC)/'x_panel.npz',OLD/'primary_pairs.npz',ROOT/'artifact/code/research_age_velocity_v3.py',
           ROOT/'artifact/code/acceptance_effects_v2.py',ROOT/'artifact/code/revision_joint.py',ROOT/'artifact/code/x_experiment.py',ROOT/'artifact/code/x_queue.py',ROOT/'artifact/code/core.py',ROOT/'artifact/code/config.json']
    paths += [OLD/f'models-{seed}.pkl' for seed in SEEDS]+[BASE/f'roles-{seed}.json' for seed in SEEDS]
    binding={'source_hashes':{str(p):sha(p) for p in paths},'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'threads':1,'threadpools':threadpool_info()},
             'seeds':SEEDS,'model_seed':1,'fit_age_seed':20261109,'validation_age_seed':20261108,'bootstrap_seeds':[20261120,20261121,20261122],
             'learner_parameters':learner(1).get_params(),'feature_columns':FEATURE_COLUMNS,'acceleration':'log1p(last15min)-log1p((last60min-last15min)/3)','budgets':[.05,.1,.2],'draws':2000}
    signature=hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest();binding['signature']=signature
    if (OUT/'binding.json').exists() and json.loads((OUT/'binding.json').read_text())['signature']!=signature:raise RuntimeError('Binding mismatch; preserve outputs and version new run')
    if (OUT/'summary.json').exists():raise RuntimeError('Completed namespace already exists')
    write(OUT/'binding.json',binding)
    p=Panel();z=np.load(Path(PROC)/'x_panel.npz');p.flag_h=z['flag_h'];ids=z['ids'];created=z['created_s'].astype(np.int64)
    flag=np.where(np.isfinite(p.flag_h),np.ceil(p.flag_h*4),1000000).astype(int);order=np.argsort(ids,kind='stable')
    hist=order[(p.group[order]=='untreated')&(p.flag_h[order]<36)&(flag[order]<=143)&(created[order]+36*3600<_ts('2024-01-01'))]
    pairs=np.load(OLD/'primary_pairs.npz');_,blocks=np.unique(created//(7*86400),return_inverse=True);nblocks=int(blocks.max()+1)
    pr,pk=pairs['placebo_rows'],pairs['placebo_ages'];tr,tk=pairs['treated_rows'],pairs['treated_ages']
    pdraw=occupied_draws(pr,blocks,nblocks,20261120);tdraw=occupied_draws(np.r_[tr,pairs['treated_matches'].ravel()],blocks,nblocks,20261122)
    results={}
    for seed in SEEDS:
        path=OUT/f'seed-{seed}.json'
        if path.exists():results[str(seed)]=json.loads(path.read_text());continue
        rank,nuisance,val=roles(hist,seed);role=json.loads((BASE/f'roles-{seed}.json').read_text())
        assert [ids_hash(ids[r]) for r in (rank,nuisance,val)]==role['id_hashes']
        write(OUT/f'prefit-{seed}.json',{'stage':'before_fit','role_counts':list(map(len,(rank,nuisance,val))),'role_id_hashes':role['id_hashes'],'signature':signature})
        fitted=pickle.loads((OLD/f'models-{seed}.pkl').read_bytes());rr,kk=age_rows(rank,flag,20261109)
        x,vel,y,xa=extra_features(p,rr,kk)
        models={'full_history':fitted['rank'],'age_velocity_acceleration':learner(1).fit(xa,np.log1p(y))}
        models.update({name:learner(1).fit(x[:,cols],np.log1p(y)) for name,cols in FEATURE_COLUMNS.items()})
        (WORK/f'models-{seed}.pkl').write_bytes(pickle.dumps(models))
        ps,py=rank_scores(p,models,pr,pk);ts,ty=rank_scores(p,models,tr,tk)
        np.testing.assert_array_equal(py,pairs['placebo_observed'])
        if seed==20261106:np.testing.assert_allclose(ps['full_history'],pairs['placebo_rank'],rtol=0,atol=0)
        vr,vk=age_rows(val,flag,20261108);vo=np.argsort(ids[vr],kind='stable');vr,vk=vr[vo],vk[vo];vs,vy=rank_scores(p,models,vr,vk)
        result={'seed':seed,'signature':signature,'roles':role['id_hashes'],'scope':'Exploratory fixed-evaluation six-seed feature ablation; conditional ranges, not equivalence or causal CIs',
            'known_untreated':known(py,ps,pr,created,blocks,nblocks,pdraw),'historical_validation':known(vy,vs,vr,created,blocks,nblocks,occupied_draws(vr,blocks,nblocks,20261121)),
            'treated_secondary':estimated(p,fitted,pairs,ts,blocks,nblocks,tdraw)}
        write(path,result);results[str(seed)]=result
        np.savez_compressed(WORK/f'scores-{seed}.npz',**{'placebo_'+k:v for k,v in ps.items()},**{'treated_'+k:v for k,v in ts.items()})
        print('seed complete',seed,'elapsed',round(time.time()-start),flush=True)
    write(OUT/'summary.json',{'signature':signature,'seeds':results,'rules':RULES,'wall_seconds':time.time()-start,'new_ranking_fits':18,
        'old_full_and_nuisance_fits_reused':True,'all_old_paper_evidence_preserved':True,'equivalence_or_acceptance_claim':False})
    print('COMPLETE',round(time.time()-start),flush=True)

if __name__=='__main__':main()
