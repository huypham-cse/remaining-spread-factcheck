"""Incident available-note risk-set timing and support only; no outcome-effect fit."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
HANDOFF=ROOT.parents[1]
RAW=ROOT/'artifact/data/raw/chuai_osf'
OUT=ROOT/'artifact/results/research-v5/riskset'
WORK=ROOT/'artifact/work/research-v5/riskset'
PROTOCOL=HANDOFF/'revision-work/EXECUTION-v5/RISKSET-PROTOCOL.md'
RANK=ROOT/'artifact/work/research-v3/age_velocity/models.pkl'
MIS='MISINFORMED_OR_POTENTIALLY_MISLEADING'
SEED_SAMPLE=20261126
SEED_FOLD=20261127
SEED_MODEL=20261128
KGRID=np.arange(8,120)
CONTROL_PROB=.02
FEATURES=['log_count','log_age','log_last_15min','log_last_hour','log_last_6h',
          'log_first_15min','log_first_hour_prefix','log_bins_since_repost','half_count_fraction',
          'log_time_since_flag','log_proposal_count','log_misleading_proposal_count',
          'log_proposals_last_hour','log_hours_since_latest_proposal',
          'creation_days_since_2024','decision_hour_UTC_sin','decision_hour_UTC_cos']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def save(name,obj):
    OUT.mkdir(parents=True,exist_ok=True);p=OUT/name
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def log(stage,**kwargs):
    print(json.dumps({'stage':stage,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kwargs}),flush=True)


def bind():
    paths=[Path(__file__),PROTOCOL,RANK,RAW/'tweet_feature_data.parquet',RAW/'note_feature_data.parquet',RAW/'retweet_ts_quarter_hour_data.parquet']
    return {str(p.relative_to(HANDOFF)).replace('\\','/'):sha(p) for p in paths}


def key_uniform(ids,k,seed):
    """Deterministic baseline-only post-age tie keys; no Python randomized hashes."""
    with np.errstate(over='ignore'):
        z=np.asarray(ids,dtype=np.uint64)*np.uint64(0x9E3779B97F4A7C15)
        z=z+np.asarray(k,dtype=np.uint64)*np.uint64(0xBF58476D1CE4E5B9)+np.uint64(seed)
        z=(z^(z>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
        z=(z^(z>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
        z=z^(z>>np.uint64(31))
    return (z>>np.uint64(11)).astype(float)/(1<<53)


def actions(display,first_written,unknown_first,s):
    display=np.asarray(display,float);written=np.asarray(first_written,float)
    incident=np.isfinite(display)&(display>s)&(display<=s+.25)
    out=np.zeros(len(display),np.int8)
    out[incident&np.isfinite(written)&(written<=s)]=1
    out[incident&np.isfinite(written)&(written>s)&~np.asarray(unknown_first,bool)]=2
    out[incident&(out==0)]=3
    return out


def eligible(flag,display,valid,s):
    return np.asarray(valid,bool)&(np.asarray(flag)<=s)&(~np.isfinite(display)|(np.asarray(display)>s))


def fold_assign(ids):
    ids=np.asarray(ids);rng=np.random.default_rng(SEED_FOLD);perm=rng.permutation(len(ids))
    f=np.empty(len(ids),np.int8);f[perm]=np.arange(len(ids))%5
    return f


def metadata():
    t=pd.read_parquet(RAW/'tweet_feature_data.parquet',columns=['tweet_id','tweet_date_interval','tweet_date_created'])
    t=t[t.tweet_date_interval=='roll-out'].set_index('tweet_id').sort_index()
    t=t[t.tweet_date_created>=pd.Timestamp('2024-01-01',tz='UTC')]
    cols=['tweet_id','note_classification','note_date_created','note_date_crh_first','note_crh_any',
          'note_crh_first_crnh_after','note_crh_all','note_crh_all_stable']
    n=pd.read_parquet(RAW/'note_feature_data.parquet',columns=cols)
    n=n[n.tweet_id.isin(t.index)].copy()
    flag=n[n.note_classification==MIS].groupby('tweet_id').note_date_created.min()
    d=n.groupby('tweet_id').note_date_crh_first.min()
    first=n[n.note_date_crh_first.notna()&n.note_date_crh_first.eq(n.tweet_id.map(d))]
    fw=first.groupby('tweet_id').note_date_created.min()
    fu=first.note_date_created.isna().groupby(first.tweet_id).any()
    unknown=n.loc[n.note_crh_any.fillna(False)&n.note_date_crh_first.isna(),'tweet_id'].unique()
    age=lambda v:(v.reindex(t.index)-t.tweet_date_created).dt.total_seconds().to_numpy()/3600
    fh,dh,wh=age(flag),age(d),age(fw)
    valid=np.isfinite(fh)&(fh>=0)&~t.index.isin(unknown)&(~np.isfinite(dh)|(dh>0))
    note_before_creation=(n.note_date_created<n.tweet_id.map(t.tweet_date_created))
    note_after_helpful=n.note_date_crh_first.notna()&(n.note_date_created>n.note_date_crh_first)
    bad_ids=np.union1d(n.loc[note_before_creation,'tweet_id'],n.loc[note_after_helpful,'tweet_id'])
    # Invalid chronology cannot define an available-note action.
    valid&=~t.index.isin(bad_ids)
    audit={'raw_eval_posts':len(t),'unknown_helpful_time_posts':int(t.index.isin(unknown).sum()),
           'invalid_display_time_posts':int((np.isfinite(dh)&(dh<=0)).sum()),
           'missing_or_negative_flag_posts':int((~np.isfinite(fh)|(fh<0)).sum()),
           'proposal_before_creation_notes':int(note_before_creation.sum()),
           'proposal_after_own_helpful_notes':int(note_after_helpful.sum()),
           'invalid_note_chronology_posts':int(t.index.isin(bad_ids).sum()),
           'earliest_helpful_missing_proposal_time_posts':int(fu.reindex(t.index,fill_value=False).sum()),
           'recorded_post_helpful_reversal_notes':int(n.note_crh_first_crnh_after.fillna(False).sum()),
           'persistence_scope':'Final status summaries do not recover duration/actual viewer visibility; no persistence filter used.',
           'core_ratings_used_as_features':False}
    created=t.tweet_date_created.to_numpy(dtype='datetime64[s]').astype(np.int64)
    data={'ids':t.index.to_numpy(dtype=np.int64),'created':created,'flag':fh,'display':dh,'written':wh,
          'unknown_first':fu.reindex(t.index,fill_value=False).to_numpy(bool),'valid':valid,'fold':fold_assign(t.index.to_numpy())}
    n['proposal_age']=(n.note_date_created-n.tweet_id.map(t.tweet_date_created)).dt.total_seconds()/3600
    return data,n,audit


def timing_audit_and_sample():
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);WORK.mkdir(parents=True,exist_ok=True)
    if (OUT/'timing_audit.json').exists():raise FileExistsError('Audit already exists; use a new version, do not overwrite')
    data,n,audit=metadata();rng=np.random.default_rng(SEED_SAMPLE);rows=[];ks=[];aa=[];full=[]
    month=data['created'].astype('datetime64[s]').astype('datetime64[M]').astype(str)
    grids=[]
    for end in (12,24,30,35.75):
        nr=0;initiated=0;available=0;union=np.zeros(len(data['ids']),bool)
        for k in range(1,round(end*4)+1):
            s=k/4;el=eligible(data['flag'],data['display'],data['valid'],s)
            a=actions(data['display'],data['written'],data['unknown_first'],s)
            nr+=int(el.sum());initiated+=int(((a>0)&el).sum());available+=int(((a==1)&el).sum());union|=el
        grids.append({'last_start_h':end,'rows':nr,'unique_posts':int(union.sum()),'all_initiations':initiated,'available_note_initiations':available})
    for k in KGRID:
        s=k/4;el=eligible(data['flag'],data['display'],data['valid'],s)
        ix=np.flatnonzero(el);a=actions(data['display'][ix],data['written'][ix],data['unknown_first'][ix],s)
        keep=(a>0)|(rng.random(len(ix))<CONTROL_PROB)
        rows.append(ix[keep]);ks.append(np.full(keep.sum(),k,np.int16));aa.append(a[keep])
        full.append({'age_h':s,'n':len(ix),'actions':np.bincount(a,minlength=4).tolist(),
                     'month_actions':{m:np.bincount(a[month[ix]==m],minlength=4).tolist() for m in np.unique(month[ix])}})
    rows=np.concatenate(rows);k=np.concatenate(ks);a=np.concatenate(aa)
    pi=np.where(a==0,CONTROL_PROB,1.);fold=data['fold'][rows]
    # Timing/private sample receipt only, no engagement outcomes.
    np.savez_compressed(WORK/'sample_timing.npz',row=rows,k=k,a=a,pi=pi,fold=fold,ids=data['ids'][rows],created=data['created'][rows])
    save('timing_audit.json',{'audit':audit,'all_original_count_grids':grids,'primary_grid':full,
         'primary_full_rows':sum(x['n'] for x in full),'primary_actions':np.sum([x['actions'] for x in full],axis=0).tolist(),
         'sample_rows':len(rows),'sample_actions':np.bincount(a,minlength=4).tolist(),
         'sample_unique_posts':int(len(np.unique(data['ids'][rows]))),'sampling_probability_A0':CONTROL_PROB,
         'sample_design_weight_sum':float((1/pi).sum()),'sample_row_sha256':hashlib.sha256(np.column_stack([data['ids'][rows],k,a]).astype(np.int64).tobytes()).hexdigest(),
         'fold_identity_sha256':hashlib.sha256(np.column_stack([data['ids'],data['fold']]).astype(np.int64).tobytes()).hexdigest(),
         'binding':bind(),'wall_seconds':time.perf_counter()-start,'no_repost_outcomes_read':True})
    log('timing_audit_complete',sample_rows=len(rows),seconds=time.perf_counter()-start)


def proposal_features(notes,ids,k):
    valid=notes[np.isfinite(notes.proposal_age)&(notes.proposal_age>=0)].sort_values(['tweet_id','proposal_age'])
    ni=valid.tweet_id.to_numpy();ages_all=valid.proposal_age.to_numpy();mis_all=valid.note_classification.to_numpy()==MIS
    uid,first=np.unique(ni,return_index=True);ends=np.r_[first[1:],len(ni)]
    # Compact sorted arrays avoid retaining a DataFrame object for every post.
    out=np.empty((len(ids),4),float)
    for j,(i,kk) in enumerate(zip(ids,k)):
        pos=np.searchsorted(uid,i);s=kk/4
        if pos==len(uid) or uid[pos]!=i:raise ValueError('Eligible row without known proposal history')
        lo,hi=first[pos],ends[pos];ages=ages_all[lo:hi];z=np.searchsorted(ages,s,side='right')
        if z==0:raise ValueError('Proposal history not available by decision time')
        earlier=ages[:z];mis=mis_all[lo:lo+z]
        out[j]=[np.log1p(z),np.log1p(mis.sum()),np.log1p((earlier>s-1).sum()),np.log1p(s-earlier[-1])]
    return out


def baseline_features(counts,k,flag,created,proposal):
    c=np.column_stack([np.zeros(len(counts),np.int64),np.cumsum(counts,axis=1,dtype=np.int64)])
    ar=np.arange(len(k));g=lambda t:c[ar,np.clip(t,0,counts.shape[1])].astype(float)
    N=g(k);last=g(k)-g(k-4);prefix=np.where(np.arange(counts.shape[1])[None,:]<k[:,None],counts,0)
    lastnonzero=np.max(np.where(prefix>0,np.arange(1,counts.shape[1]+1)[None,:],0),axis=1)
    hour=((created+k*900)%86400)/3600
    X=np.column_stack([np.log1p(N),np.log(k/4),np.log1p(N-g(k-1)),np.log1p(last),np.log1p(N-g(k-24)),
         np.log1p(g(np.minimum(k,1))),np.log1p(g(np.minimum(k,4))),np.log1p(k-lastnonzero),g(k//2)/np.maximum(N,1),
         np.log1p(k/4-flag),proposal,(created-np.datetime64('2024-01-01').astype('datetime64[s]').astype(np.int64))/86400,
         np.sin(hour*2*np.pi/24),np.cos(hour*2*np.pi/24)])
    if not np.isfinite(X).all():raise ValueError('Nonfinite baseline features')
    return X.astype(np.float32),last


def weighted_boundary(score,tie,w,q=.1):
    score=np.asarray(score);tie=np.asarray(tie);w=np.asarray(w)
    if not len(score) or not np.isfinite(score).all() or not (w>0).all():raise ValueError('Invalid calibration')
    order=np.lexsort((tie,-score));cum=np.cumsum(w[order]);j=min(np.searchsorted(cum,q*w.sum()),len(order)-1);b=order[j]
    return {'score':float(score[b]),'tie':float(tie[b]),'q':q,'calibration_mass':float(cum[j]/w.sum()),'maximum_row_mass':float(w.max()/w.sum())}


def selected(score,tie,b):
    return (score>b['score'])|((score==b['score'])&(tie<=b['tie']))


def prepare():
    start=time.perf_counter();z=dict(np.load(WORK/'sample_timing.npz'));data,notes,_=metadata()
    if (WORK/'baseline_sample.npz').exists():raise FileExistsError('Prepared baseline already exists')
    unique,inv=np.unique(z['ids'],return_inverse=True);counts=np.zeros((len(unique),119),np.int32);seen=np.zeros_like(counts,bool)
    parquet=pq.ParquetFile(RAW/'retweet_ts_quarter_hour_data.parquet')
    for number,batch in enumerate(parquet.iter_batches(batch_size=150000,columns=['tweet_id','tweet_age_hours','tweet_retweet_count'],use_threads=False)):
        ident=batch.column(0).to_numpy();age=batch.column(1).to_numpy();v=batch.column(2).to_numpy();keep=age<=29.75
        ident,age,v=ident[keep],age[keep],v[keep];pos=np.searchsorted(unique,ident);ok=pos<len(unique);ok[ok]&=unique[pos[ok]]==ident[ok]
        pos,age,v=pos[ok],age[ok],v[ok];kk=np.rint(age*4).astype(int)-1
        if (v<0).any() or (kk<0).any() or (kk>=119).any() or np.any(np.abs(age*4-np.rint(age*4))>1e-6):raise ValueError('Invalid bin/count')
        if seen[pos,kk].any():raise ValueError('Duplicate baseline count bin')
        counts[pos,kk]=v;seen[pos,kk]=True
        if (number+1)%80==0:log('streaming_baselines',batches=number+1)
    if not seen.all():raise ValueError('Missing baseline bins; not zero-imputed')
    proposal=proposal_features(notes,z['ids'],z['k']);rank=joblib.load(RANK)['age_velocity']
    x=np.empty((len(inv),len(FEATURES)),np.float32);velocity=np.empty(len(inv));rscore=np.empty(len(inv))
    for lo in range(0,len(inv),10000):
        sl=slice(lo,min(lo+10000,len(inv)));xx,v=baseline_features(counts[inv[sl]],z['k'][sl],data['flag'][z['row'][sl]],z['created'][sl],proposal[sl]);x[sl]=xx;velocity[sl]=v
        with threadpool_limits(limits=1):rscore[sl]=rank.predict(np.column_stack([np.log(z['k'][sl]/4),np.log1p(v)]))
    tr=key_uniform(z['ids'],z['k'],20261129);tv=key_uniform(z['ids'],z['k'],20261130);cal=z['fold']==0;w=1/z['pi']
    br=weighted_boundary(rscore[cal],tr[cal],w[cal]);bv=weighted_boundary(velocity[cal],tv[cal],w[cal])
    pr=selected(rscore,tr,br);pv=selected(velocity,tv,bv);region=np.where(pr&~pv,1,np.where(pv&~pr,2,0)).astype(np.int8)
    np.savez_compressed(WORK/'baseline_sample.npz',**z,x=x,rscore=rscore,velocity=velocity,region=region)
    save('baseline_manifest.json',{'features':FEATURES,'rows':len(x),'policy_calibration_fold':0,'policy_evaluation_folds':[1,2,3,4],
         'remaining_score':'Frozen historical age+velocity prediction of remaining spread to age36; not six-hour-optimal score',
         'ranking_cache_sha256':sha(RANK),'boundaries':{'remaining':br,'velocity':bv},
         'evaluation_selection_mass':{'remaining':float(w[(~cal)&pr].sum()/w[~cal].sum()),'velocity':float(w[(~cal)&pv].sum()/w[~cal].sum())},
         'region_sample_counts':np.bincount(region[~cal],minlength=3).tolist(),'region_HT_mass':np.bincount(region[~cal],weights=w[~cal],minlength=3).tolist(),
         'private_baseline_sha256':sha(WORK/'baseline_sample.npz'),'binding':bind(),'wall_seconds':time.perf_counter()-start,
         'future_sixhour_outcomes_computed':False,'all_threads_one':True})
    log('baseline_prepared',rows=len(x),seconds=time.perf_counter()-start)


def ess(w):
    w=np.asarray(w,float)
    return float(w.sum()**2/(w@w)) if len(w) and np.isfinite(w).all() and (w>=0).all() and w@w>0 else None


def support(ids,a,e,pi,region=None):
    n=len(a);w=1/pi;result={'sample_n':n,'HT_opportunity_mass':float(w.sum()),'sample_actions':np.bincount(a,minlength=4).tolist()}
    if not n:return {**result,'status':'empty','gate_pass':False}
    valid=np.isfinite(e).all()&(e[:,0]>0).all()&(e[:,1]>0).all()
    result['nonfinite_rows']=int((~np.isfinite(e).all(1)).sum());result['exact_zero_e0']=int((e[:,0]==0).sum());result['exact_zero_e1']=int((e[:,1]==0).sum())
    result['propensity_quantiles']={f'e{j}':np.quantile(e[:,j],[0,.01,.1,.5,.9,.99,1]).tolist() if np.isfinite(e[:,j]).all() else None for j in (0,1)}
    case=a==1;result['distinct_A1_posts']=int(len(np.unique(ids[case])))
    if not valid:return {**result,'status':'unsupported_nonpositive_or_nonfinite_probabilities','gate_pass':False}
    tw=1/e[case,1];u,iv=np.unique(ids[case],return_inverse=True);postw=np.bincount(iv,weights=tw)
    result['A1_ipw_ESS']=ess(tw);result['A1_post_total_ESS']=ess(postw);result['A1_max_inverse_propensity']=float(tw.max()) if len(tw) else None
    result['A1_max_post_weight_share']=float(postw.max()/postw.sum()) if len(postw) else None
    ctrl=a==0;cw=1/e[ctrl,0];ht=w[ctrl]
    result['A0_full_population_ESS_HT_estimate']=float((ht@cw)**2/(ht@(cw*cw))) if len(cw) else None
    result['A0_sample_weighted_ESS']=ess(ht*cw)
    result['weighted_multiclass_brier']=float(np.average(np.sum((np.eye(4)[a]-e)**2,axis=1),weights=w))
    result['calibration']=[{'action':j,'HT_observed_fraction':float(w[a==j].sum()/w.sum()),'HT_mean_prediction':float(np.average(e[:,j],weights=w))} for j in range(4)]
    result['gate_pass']=bool(result['distinct_A1_posts']>=100 and result['A1_post_total_ESS'] is not None and result['A1_post_total_ESS']>=max(50,.1*result['distinct_A1_posts']) and result['A1_max_post_weight_share']<=.1)
    result['status']='descriptive_support_only_no_identification_or_coverage_guarantee'
    return result


def fit_propensity():
    start=time.perf_counter();z=dict(np.load(WORK/'baseline_sample.npz'));x=z['x'];a=z['a'];fold=z['fold'];w=1/z['pi']
    if (OUT/'support.json').exists():raise FileExistsError('Support already exists')
    expected=json.loads((OUT/'baseline_manifest.json').read_text())
    if sha(WORK/'baseline_sample.npz')!=expected['private_baseline_sha256'] or expected['binding']!=bind():raise ValueError('Prepared source/protocol/input binding changed')
    spec={'max_iter':100,'max_leaf_nodes':15,'min_samples_leaf':100,'learning_rate':.08,'l2_regularization':1.,'early_stopping':False,'random_state':SEED_MODEL}
    save('propensity_prefit_manifest.json',{'binding':bind(),'spec':spec,'sample_weights':'1/inclusion_probability','fold_unit':'actual post identity','no_effect_fit':True,'environment':{'python':platform.python_version(),'numpy':np.__version__,'threads':{k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}}})
    e=np.full((len(a),4),np.nan);progress=[]
    for f in range(5):
        tr=fold!=f;te=fold==f;classes=np.unique(a[tr]);record={'fold':f,'train_rows':int(tr.sum()),'test_rows':int(te.sum()),'train_actions':np.bincount(a[tr],minlength=4).tolist()}
        if not {0,1}.issubset(classes):record['status']='failed_missing_primary_class'
        else:
            with threadpool_limits(limits=1):
                model=HistGradientBoostingClassifier(**spec).fit(x[tr],a[tr],sample_weight=w[tr]);pred=model.predict_proba(x[te])
            e[te]=0;e[np.ix_(te,model.classes_.astype(int))]=pred;record['status']='fitted'
        progress.append(record);save(f'fold-{f}.json',{**record,'elapsed_seconds':time.perf_counter()-start});log('propensity_fold',**record)
    np.savez_compressed(WORK/'oof_propensity.npz',probabilities=e,ids=z['ids'],k=z['k'],fold=fold)
    result={'overall':support(z['ids'],a,e,z['pi']),'policy_evaluation':{},'age_month_cells':[],
            'binding':bind(),'folds':progress,'effect_fit_performed':False,'wall_seconds':time.perf_counter()-start,
            'scope':'Assignment support only; A2/A3 retained in full risk-set probabilities; no clipping or future-status controls.'}
    evalmask=fold!=0;months=z['created'].astype('datetime64[s]').astype('datetime64[M]').astype(str);bands=np.searchsorted([6,12,18,24],z['k']/4,side='right')
    for name,r in [('R_only',1),('velocity_only',2)]:
        keep=evalmask&(z['region']==r);v=support(z['ids'][keep],a[keep],e[keep],z['pi'][keep]);cellfails=[]
        for band in np.unique(bands[keep]):
            for m in np.unique(months[keep]):
                mask=keep&(bands==band)&(months==m);distinct=int(len(np.unique(z['ids'][mask&(a==1)])))
                cell={'region':name,'age_band':int(band),'month':m,'sample_n':int(mask.sum()),'distinct_A1_posts':distinct,'gate_pass':distinct>=5};result['age_month_cells'].append(cell)
                if not cell['gate_pass']:cellfails.append(cell)
        v['age_month_cell_failures']=len(cellfails);v['gate_pass']=bool(v['gate_pass'] and not cellfails);result['policy_evaluation'][name]=v
    result['support_gate_pass']=all(v['gate_pass'] for v in result['policy_evaluation'].values())
    result['next_effect_stage']='requires separate estimand/inference review and root go, regardless of support result'
    save('support.json',result);log('support_complete',seconds=time.perf_counter()-start,gate=result['support_gate_pass'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['timing','prepare','propensity']);args=parser.parse_args()
    {'timing':timing_audit_and_sample,'prepare':prepare,'propensity':fit_propensity}[args.stage]()
