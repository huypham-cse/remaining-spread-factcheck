"""Fair feature/target ablation on every frozen cascade/delay/label cell; no old writes."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import hashlib,json,time,platform
from pathlib import Path
import numpy as np
import sklearn,scipy
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits,threadpool_info
from core import Cascades,CFG
LIMITER=threadpool_limits(1)
ROOT=Path(__file__).resolve().parents[2];HANDOFF=ROOT.parents[1]
OUT=ROOT/'artifact/results/research-v6/cross-source';WORK=ROOT/'artifact/work/research-v6/cross-source'
PROTOCOL=HANDOFF/'revision-work/EXECUTION-v6/CROSS-SOURCE-PROTOCOL.md'
BUDGETS=(.05,.1,.2);N_DRAWS=40;N_BOOT=200
RULES=('full_remaining','age_velocity','full_terminal','velocity','velocity_horizon','size_so_far','oracle_terminal')
PAIRS=(('full_remaining','full_terminal'),('full_remaining','age_velocity'),('age_velocity','full_terminal'),
       ('full_remaining','velocity'),('age_velocity','velocity'),('full_remaining','size_so_far'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def arrsha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def sanitize(x):
    if isinstance(x,np.ndarray):return sanitize(x.tolist())
    if isinstance(x,np.generic):return sanitize(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    if isinstance(x,dict):return {str(k):sanitize(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [sanitize(v) for v in x]
    return x
def write(p,obj):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(sanitize(obj),f,indent=2,allow_nan=False);f.write('\n')
def learner(seed):return HistGradientBoostingRegressor(max_iter=200,learning_rate=.08,max_leaf_nodes=31,min_samples_leaf=50,random_state=seed)
def stream(dataset,clock,draw,tag):return np.random.default_rng(np.random.SeedSequence([20261141,dataset,clock,draw,tag]))
def tie_ranks(ids):
    ids=np.asarray(ids).astype(str);o=np.lexsort((np.arange(len(ids)),ids));rank=np.empty(len(ids),int);rank[o]=np.arange(len(ids));return rank
def metrics(scores,gain,ties,indices):
    """Rows are paired bootstrap populations; deterministic source-ID ties."""
    idx=np.asarray(indices,int);g=np.asarray(gain)[idx];ranks=np.asarray(ties)[idx];n=idx.shape[1]
    kk=np.array([max(1,round(q*n)) for q in BUDGETS]);best=np.cumsum(np.sort(g,axis=1)[:,::-1],axis=1)[:,kk-1]
    sums=np.empty((len(idx),len(BUDGETS),len(RULES)))
    for j,name in enumerate(RULES):
        order=np.lexsort((ranks,-np.asarray(scores[name])[idx]),axis=1)
        cs=np.cumsum(np.take_along_axis(g,order,axis=1),axis=1);sums[:,:,j]=cs[:,kk-1]
    with np.errstate(divide='ignore',invalid='ignore'):values=np.where(best[:,:,None]>0,sums/best[:,:,None],np.nan)
    return values,sums/kk[None,:,None],best
def stat(point,boot):
    p=np.asarray(point,float);z=np.asarray(boot,float).ravel();bad=int((~np.isfinite(z)).sum());pbad=int((~np.isfinite(p)).sum())
    return {'point':float(p.mean()) if pbad==0 else None,'conditional_mixture_range':np.percentile(z,[2.5,97.5]).tolist() if bad==0 and pbad==0 else None,
       'invalid_point_draws':pbad,'invalid_bootstrap_replicates':bad,'status':'supported' if bad==0 and pbad==0 else 'unsupported_denominator_or_nonfinite'}
def summarize(acc,n):
    pv=np.stack(acc['point_value']);pm=np.stack(acc['point_mean']);bv=np.concatenate(acc['boot_value']);bm=np.concatenate(acc['boot_mean'])
    out={'n_eval':n,'n_delay_draws':len(pv),'n_bootstrap_per_draw':N_BOOT,'budgets':{},'scope':'Known future spread with generated decision ages; conditional draw/bootstrap mixtures, not causal benefits or nominal CIs'}
    for qi,q in enumerate(BUDGETS):
        cell={'K':max(1,round(q*n)),'rules':{},'paired':{}}
        for j,r in enumerate(RULES):cell['rules'][r]={'oracle_normalized_value':stat(pv[:,qi,j],bv[:,qi,j]),'mean_remaining_per_selected':stat(pm[:,qi,j],bm[:,qi,j])}
        for a,b in PAIRS:
            ia,ib=RULES.index(a),RULES.index(b)
            cell['paired'][a+'-'+b]={'oracle_normalized_value_difference':stat(pv[:,qi,ia]-pv[:,qi,ib],bv[:,qi,ia]-bv[:,qi,ib]),
                'mean_remaining_difference':stat(pm[:,qi,ia]-pm[:,qi,ib],bm[:,qi,ia]-bm[:,qi,ib])}
        out['budgets'][str(q)]=cell
    return out
def main():
    if OUT.exists() or WORK.exists():raise RuntimeError('Preserve prior run; version interrupted namespace rather than overwrite')
    OUT.mkdir(parents=True);WORK.mkdir(parents=True);started=time.monotonic()
    paths=[Path(__file__),Path(__file__).with_name('test_research_cross_source_v6.py'),PROTOCOL,
       ROOT/'artifact/code/core.py',ROOT/'artifact/code/semi_synth.py',ROOT/'artifact/code/config.json',
       ROOT/'artifact/data/processed/twitter.npz',ROOT/'artifact/data/processed/weibo.npz',ROOT/'artifact/results/cn_delays.npz',ROOT/'artifact/results/descriptives.json']
    binding={'inputs':{str(p):sha(p) for p in paths},'settings':learner(20261005).get_params(),
       'draws':N_DRAWS,'bootstraps_per_draw':N_BOOT,'budgets':BUDGETS,'rules':RULES,'pairs':PAIRS,
       'rng':'SeedSequence([20261141,dataset_index,clock_index,draw_index,stream_tag]); delay0/bootstrap1',
       'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'threadpools':threadpool_info()},
       'new_lineage':'new matched delay streams and stable-ID ties; does not overwrite/reproduce old random-tie aggregate numbers'}
    write(OUT/'pre-fit-manifest.json',binding)
    delays=np.load(ROOT/'artifact/results/cn_delays.npz')['delay_min'];delays=delays[delays<36*60]
    assert len(delays)>0 and np.isfinite(delays).all() and np.min(delays)>=0
    desc=json.loads((ROOT/'artifact/results/descriptives.json').read_text());summary={'cells':{},'protocol':str(PROTOCOL),'primary':'matched false top10, separately Twitter/Weibo','fits':0}
    for di,name in enumerate(('twitter','weibo')):
        base=Cascades(name);assert len(np.unique(base.ids))==base.n
        assert base.n=={'twitter':2139,'weibo':4664}[name]
        assert int(np.sum(base.labels==CFG['primary_label']))=={'twitter':575,'weibo':2313}[name]
        assert np.isfinite(base.t).all() and np.min(base.t)>=0
        assert all(np.all(np.diff(base.times(i))>=0) for i in range(base.n))
        for ci,clock in enumerate(('matched','raw')):
            scale=float(desc[name]['false']['matched_scale']) if clock=='matched' else 1.;H=36*60*scale;window=60*scale
            C=base.truncated(H);ids_rank=tie_ranks(C.ids);subsets={'false':np.flatnonzero(C.labels==CFG['primary_label']),'all':np.arange(C.n)}
            co=OUT/(name+'-'+clock);cw=WORK/(name+'-'+clock);co.mkdir();cw.mkdir()
            acc={s:{k:[] for k in ('point_value','point_mean','boot_value','boot_mean')} for s in subsets}
            write(co/'before-fit.json',{'source_rows':C.n,'ids_sha256':arrsha(C.ids),'subset_counts':{s:len(ix) for s,ix in subsets.items()},
                'scale':scale,'horizon_minutes':H,'velocity_window_minutes':window,'feature_columns_reduced':[1,3],
                'full_terminal_target':'C.V after truncation, not lifetime popularity','labels_used_as_features':False})
            for d in range(N_DRAWS):
                t=time.monotonic();tau=stream(di,ci,d,0).choice(delays,C.n)*scale
                x,names,n,v=C.features(tau,window);y=C.V-n;assert np.min(y)>=0 and np.isfinite(x).all()
                seed=20261005+1000*d;folds=list(KFold(5,shuffle=True,random_state=seed).split(x));foldid=np.full(C.n,-1,int)
                write(co/f'draw-{d:02d}-before-fit.json',{'draw':d,'tau_sha256':arrsha(tau),'model_seed':seed,
                    'R_target_sha256':arrsha(y),'terminal_target_sha256':arrsha(C.V),
                    'folds':[{'train_rows_sha256':arrsha(tr),'test_rows_sha256':arrsha(te),'train_n':len(tr),'test_n':len(te)} for tr,te in folds]})
                scores={r:np.empty(C.n) for r in ('full_remaining','age_velocity','full_terminal')};fits=[]
                for fi,(tr,te) in enumerate(folds):
                    assert not np.intersect1d(tr,te).size;foldid[te]=fi
                    for r,cols,target in (('full_remaining',np.arange(10),y),('age_velocity',np.array([1,3]),y),('full_terminal',np.arange(10),C.V)):
                        fitstart=time.monotonic();m=learner(seed).fit(x[tr][:,cols],np.log1p(target[tr]));scores[r][te]=m.predict(x[te][:,cols]);summary['fits']+=1
                        fits.append({'fold':fi,'rule':r,'train_rows_sha256':arrsha(tr),'test_rows_sha256':arrsha(te),'train_n':len(tr),'test_n':len(te),
                           'model_random_state':seed,'actual_iterations':int(m.n_iter_),'features':int(m.n_features_in_),'wall_seconds':time.monotonic()-fitstart})
                assert np.all(foldid>=0) and all(np.isfinite(z).all() for z in scores.values())
                scores.update(velocity=v,velocity_horizon=v*np.maximum(H-tau,0),size_so_far=n,oracle_terminal=C.V)
                pv={};pm={};bv={};bm={};brng=stream(di,ci,d,1)
                for subset,ix in subsets.items():
                    sv={r:z[ix] for r,z in scores.items()};sy=y[ix];tie=ids_rank[ix]
                    a,b,_=metrics(sv,sy,tie,np.arange(len(ix))[None,:]);pv[subset]=a[0];pm[subset]=b[0]
                    bi=brng.integers(0,len(ix),(N_BOOT,len(ix)));zv=[];zm=[]
                    for start in range(0,N_BOOT,25):
                        a,b,_=metrics(sv,sy,tie,bi[start:start+25]);zv.append(a);zm.append(b)
                    bv[subset]=np.concatenate(zv);bm[subset]=np.concatenate(zm)
                    acc[subset]['point_value'].append(pv[subset]);acc[subset]['point_mean'].append(pm[subset]);acc[subset]['boot_value'].append(bv[subset]);acc[subset]['boot_mean'].append(bm[subset])
                np.savez_compressed(cw/f'draw-{d:02d}.npz',tau=tau,remaining=y,fold=foldid,**{'score_'+r:z for r,z in scores.items()},
                    **{'point_value_'+s:z for s,z in pv.items()},**{'point_mean_'+s:z for s,z in pm.items()},**{'boot_value_'+s:z for s,z in bv.items()},**{'boot_mean_'+s:z for s,z in bm.items()})
                write(co/f'draw-{d:02d}.json',{'draw':d,'feature_names':names,'tau_sha256':arrsha(tau),'fold_ids_sha256':arrsha(foldid),'n_fits':len(fits),'fits':fits,'wall_seconds':time.monotonic()-t})
                print(name,clock,'draw',d+1,'of',N_DRAWS,'seconds',round(time.monotonic()-t,2),'elapsed',round(time.monotonic()-started),flush=True)
                with (OUT/'execution.jsonl').open('a',encoding='utf-8') as log:log.write(json.dumps({'dataset':name,'clock':clock,'completed_draws':d+1,'draw_seconds':time.monotonic()-t,'elapsed_seconds':time.monotonic()-started})+'\n')
            for subset,ix in subsets.items():summary['cells'][name+'-'+clock+'-'+subset]=summarize(acc[subset],len(ix))
            write(co/'summary.json',{'cells':{s:summary['cells'][name+'-'+clock+'-'+s] for s in subsets}})
            del acc,x
    summary.update(wall_seconds=time.monotonic()-started,all_bound_inputs_unchanged=all(sha(Path(p))==h for p,h in binding['inputs'].items()),
       scope='2400 matched-capacity crossfit models; all8cells, no causal/equivalence/transported-model claim')
    write(OUT/'summary.json',summary);print('COMPLETE',summary['fits'],round(summary['wall_seconds']),flush=True)
if __name__=='__main__':main()
