"""CPU-only common-landmark INITIATION/DEFERRAL feasibility, not effect estimation.

Uses raw rollout timing data without future never-displayed cohort selection.
Primary propensity features contain only pre-landmark trajectories, flag timing
and calendar. Snapshot author metadata are summarized as timing-unknown only.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
RAW=ROOT/'artifact/data/raw/chuai_osf'
OUT=ROOT/'artifact/results/acceptance-v2/overlap'
SEED=20261117
LANDMARKS=(2,6,12)
FEATURES=['log_count','log_age','log_last_15min','log_last_hour','log_last_6h',
          'log_first_15min','log_first_hour','log_bins_since_last_repost','half_count_fraction',
          'log_time_since_first_flag','creation_days_since_2024','creation_hour_UTC_sin','creation_hour_UTC_cos']
MIS='MISINFORMED_OR_POTENTIALLY_MISLEADING'


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()


def save(name,value):
    OUT.mkdir(parents=True,exist_ok=True);p=OUT/name;t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8');t.replace(p)


def quantiles(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    return {str(q):float(np.quantile(x,q)) for q in [0,.001,.01,.05,.1,.25,.5,.75,.9,.95,.99,.999,1]} if len(x) else None


def weights_summary(w):
    w=np.asarray(w,float);finite=np.isfinite(w)&(w>=0)
    if not finite.all():return {'status':'nonfinite_or_negative_weights','n':len(w),'invalid':int((~finite).sum()),'ess':None}
    total=float(w.sum());sq=float(w@w)
    return {'status':'supported_numerically' if total>0 else 'zero_total_weight','n':len(w),'invalid':0,
            'ess':float(total*total/sq) if sq>0 else None,'weight_sum':total,'max':float(w.max()) if len(w) else None,
            'largest_1pct_share':float(np.sort(w)[-max(1,round(.01*len(w))):].sum()/total) if total>0 else None}


def diagnosis(a,e):
    a=np.asarray(a,int);e=np.asarray(e,float);finite=np.isfinite(e)
    result={'n':len(a),'initiations':int(a.sum()),'prevalence':float(a.mean()) if len(a) else None,
            'nonfinite_predictions':int((~finite).sum()),'exact_zero_predictions':int((e==0).sum()),'exact_one_predictions':int((e==1).sum()),
            'propensity_quantiles_all':quantiles(e),'propensity_quantiles_initiated':quantiles(e[a==1]),'propensity_quantiles_deferred':quantiles(e[a==0])}
    if not len(a) or not finite.all():result['status']='empty_or_nonfinite_predictions';return result
    result['status']='descriptive_only_no_positivity_guarantee'
    result['brier']=float(brier_score_loss(a,e));result['mean_predicted_propensity']=float(e.mean())
    # Clipping is only sklearn's numerical log-loss convention, never used for IPW.
    result['log_loss_numerical_convention']=float(log_loss(a,e,labels=[0,1]))
    if len(np.unique(a))==2:
        result['roc_auc']=float(roc_auc_score(a,e));result['average_precision']=float(average_precision_score(a,e))
    result['fractions_in_propensity_ranges']={f'{lo}:{hi}':float(((e>=lo)&(e<=hi)).mean()) for lo,hi in [(0.01,.99),(.025,.975),(.05,.95),(.1,.9)]}
    with np.errstate(divide='ignore',invalid='ignore'):
        wt=1/e[a==1];wc=1/(1-e[a==0]);att=e[a==0]/(1-e[a==0])
    result['untrimmed_weights']={'ATE_treated':weights_summary(wt),'ATE_control':weights_summary(wc),'ATT_control_odds':weights_summary(att)}
    bins=np.array([0,.001,.005,.01,.025,.05,.1,.2,.5,1.00000001]);idx=np.searchsorted(bins,e,side='right')-1
    result['calibration_bins']=[{'lower':float(bins[j]),'upper':float(min(1,bins[j+1])),'n':int((idx==j).sum()),
         'initiations':int(a[idx==j].sum()),'mean_prediction':float(e[idx==j].mean()) if (idx==j).any() else None,
         'observed_fraction':float(a[idx==j].mean()) if (idx==j).any() else None} for j in range(len(bins)-1)]
    return result


def prepare():
    features=pd.read_parquet(RAW/'tweet_feature_data.parquet')
    features=features[features['tweet_date_interval']=='roll-out'].set_index('tweet_id').sort_index()
    notes=pd.read_parquet(RAW/'note_feature_data.parquet',columns=['tweet_id','note_classification','note_date_created','note_date_crh_first','note_crh_any'])
    flag=notes.loc[notes['note_classification']==MIS].groupby('tweet_id')['note_date_created'].min()
    display=notes.groupby('tweet_id')['note_date_crh_first'].min()
    unknown=notes.loc[notes['note_crh_any'].fillna(False)&notes['note_date_crh_first'].isna(),'tweet_id'].unique()
    created=features['tweet_date_created']
    fh=(flag.reindex(features.index)-created).dt.total_seconds().to_numpy()/3600
    dh=(display.reindex(features.index)-created).dt.total_seconds().to_numpy()/3600
    date=created.to_numpy(dtype='datetime64[s]');s=date.astype(np.int64)
    eval_date=s>=np.datetime64('2024-01-01').astype('datetime64[s]').astype(np.int64)
    unknown_mask=features.index.isin(unknown)
    valid_flag=np.isfinite(fh)&(fh>=0)
    invalid_display=np.isfinite(dh)&(dh<=0)
    candidate=eval_date&valid_flag&(fh<=12)&(~np.isfinite(dh)|(dh>2))&~unknown_mask&~invalid_display
    table=features.iloc[np.flatnonzero(candidate)].copy();ids=table.index.to_numpy();fh=fh[candidate];dh=dh[candidate];s=s[candidate]
    audit={'raw_rollout_posts':len(features),'rollout_posts_created_2024':int(eval_date.sum()),
           'eval_unknown_helpful_time_posts':int((eval_date&unknown_mask).sum()),
           'eval_invalid_first_display_time_posts':int((eval_date&invalid_display).sum()),
           'eval_missing_or_negative_flag_posts':int((eval_date&~valid_flag).sum()),'candidate_union':len(ids),
           'selection':'Any misleading-class flag by at least one landmark; no ANY prior helpful display at that landmark. No never-displayed future-status selection.',
           'unknown_timing_policy':'Exclude posts with any note reported ever helpful but missing its first-helpful timestamp; chronology otherwise unknowable. This is a data-availability restriction.'}
    # Only 48 baseline bins are retained. Read the long table in bounded batches.
    counts=np.zeros((len(ids),48),np.int32);seen=np.zeros((len(ids),48),bool)
    parquet=pq.ParquetFile(RAW/'retweet_ts_quarter_hour_data.parquet')
    for number,batch in enumerate(parquet.iter_batches(batch_size=250000,columns=['tweet_id','tweet_age_hours','tweet_retweet_count'],use_threads=False)):
        ident=batch.column(0).to_numpy();age=batch.column(1).to_numpy();values=batch.column(2).to_numpy()
        keep=age<=12
        ident,age,values=ident[keep],age[keep],values[keep]
        pos=np.searchsorted(ids,ident);ok=pos<len(ids);ok[ok]&=ids[pos[ok]]==ident[ok]
        pos,age,values=pos[ok],age[ok],values[ok]
        bins=np.rint(age*4).astype(int)-1
        if len(values) and (np.any(values<0) or np.any(bins<0) or np.any(bins>=48)):raise ValueError('Invalid baseline count/bin')
        counts[pos,bins]=values;seen[pos,bins]=True
        if (number+1)%40==0:print(json.dumps({'streamed_batches':number+1}),flush=True)
    if not seen.all():raise ValueError('Missing baseline bins; no zero imputation permitted')
    cum=np.column_stack([np.zeros(len(ids),np.int64),counts.cumsum(1,dtype=np.int64)])
    identities=[];xx=[];aa=[];ss=[];future=[];agegroups=[];snap=[]
    for landmark in LANDMARKS:
        rows=np.flatnonzero((fh<=landmark)&(~np.isfinite(dh)|(dh>landmark)))
        k=4*landmark;c=cum[rows];N=c[:,k].astype(float)
        g=lambda j:c[:,max(j,0)].astype(float)
        nz=counts[rows,:k]>0;last=np.max(np.where(nz,np.arange(1,k+1)[None,:],0),axis=1)
        hour=(s[rows]%86400)/3600
        x=np.column_stack([np.log1p(N),np.full(len(rows),np.log(landmark)),np.log1p(N-g(k-1)),np.log1p(N-g(k-4)),
            np.log1p(N-g(k-24)),np.log1p(g(1)),np.log1p(g(4)),np.log1p(k-last),g(k//2)/np.maximum(N,1),
            np.log1p(landmark-fh[rows]),(s[rows]-np.datetime64('2024-01-01').astype('datetime64[s]').astype(np.int64))/86400,
            np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24)])
        label=np.isfinite(dh[rows])&(dh[rows]<=landmark+.25)
        identities.append(ids[rows]);xx.append(x);aa.append(label.astype(int));ss.append(s[rows]);agegroups.append(np.full(len(rows),landmark))
        future.append(np.where(np.isfinite(dh[rows])&(dh[rows]>landmark+.25),dh[rows],np.nan))
        snap.append(rows)
    return np.concatenate(identities),np.vstack(xx).astype(np.float32),np.concatenate(aa),np.concatenate(ss),np.concatenate(agegroups),np.concatenate(future),table,audit,snap


def main():
    start=time.time();OUT.mkdir(parents=True,exist_ok=True)
    ids,x,a,created,landmark,future,snapshot,audit,snap=prepare()
    unique=np.unique(ids);rng=np.random.default_rng(SEED);perm=rng.permutation(len(unique));ufold=np.empty(len(unique),int);ufold[perm]=np.arange(len(unique))%5
    folds=ufold[np.searchsorted(unique,ids)];e=np.full(len(a),np.nan)
    months=created.astype('datetime64[s]').astype('datetime64[M]').astype(str)
    spec={'max_iter':100,'max_leaf_nodes':15,'min_samples_leaf':100,'learning_rate':.08,'l2_regularization':1.,'early_stopping':False,'random_state':SEED}
    binding={p.relative_to(ROOT).as_posix():sha(p) for p in [Path(__file__).resolve(),RAW/'tweet_feature_data.parquet',RAW/'note_feature_data.parquet',RAW/'retweet_ts_quarter_hour_data.parquet']}
    manifest={'seed':SEED,'landmarks_hours':list(LANDMARKS),'window_hours':.25,'features':FEATURES,'model':spec,'folds':5,
        'fold_unit':'Actual post identity, same fold across all landmark rows','row_count':len(a),'unique_posts':len(unique),
        'identity_sha256':hashlib.sha256(unique.astype(np.int64).tobytes()).hexdigest(),'fold_assignment_sha256':hashlib.sha256(np.column_stack([unique,ufold]).astype(np.int64).tobytes()).hexdigest(),
        'binding':binding,'timing_audit':audit,'outcome':'First ANY helpful note display in(s,s+15min] vs no display in that window, conditional on flag bys and no display<=s.',
        'scope':'Assignment/overlap feasibility only; later-display controls are natural-course deferral, not sustained no-note controls. No treatment-effect estimation.'}
    save('design_manifest.json',manifest);print(json.dumps({'stage':'prefit_manifest','n_rows':len(a),'initiations':int(a.sum()),'unique_posts':len(unique)}),flush=True)
    foldlog=[]
    for fold in range(5):
        train=folds!=fold;test=~train
        record={'fold':fold,'train_n':int(train.sum()),'test_n':int(test.sum()),'train_initiations':int(a[train].sum()),'test_initiations':int(a[test].sum())}
        if len(np.unique(a[train]))<2:record['status']='unsupported_one_training_class'
        else:
            with threadpool_limits(limits=1):
                model=HistGradientBoostingClassifier(**spec).fit(x[train],a[train]);e[test]=model.predict_proba(x[test])[:,1]
            record['status']='fitted'
        foldlog.append(record);save('fold_progress.json',{'completed':foldlog,'elapsed_seconds':time.time()-start});print(json.dumps(record),flush=True)
    result={'design':manifest,'overall':diagnosis(a,e),'by_landmark':{},'by_month_landmark':[],
            'feature_distribution':[],'snapshot_metadata_timing':'Provider author features may be measured after the landmark. Excluded from primary model; no contemporaneous-baseline claim.',
            'fold_progress':foldlog,'no_observation_dropped_for_propensity':True,'no_weight_clipping':True}
    for age in LANDMARKS:
        keep=landmark==age;v=diagnosis(a[keep],e[keep]);v['deferred_with_later_display']=int(((a==0)&np.isfinite(future)&keep).sum());v['deferred_with_later_display_after_36h']=int(((a==0)&(future>36)&keep).sum())
        result['by_landmark'][str(age)]=v
        for month in np.unique(months):
            m=keep&(months==month);r=diagnosis(a[m],e[m]);r.update(landmark_hours=age,creation_month=month,deferred_with_later_display=int(((a==0)&np.isfinite(future)&m).sum()));result['by_month_landmark'].append(r)
    for j,name in enumerate(FEATURES):
        v0=x[a==0,j].astype(float);v1=x[a==1,j].astype(float);sd=np.sqrt((v0.var()+v1.var())/2)
        result['feature_distribution'].append({'feature':name,'initiated_mean':float(v1.mean()),'deferred_mean':float(v0.mean()),'smd':float((v1.mean()-v0.mean())/sd) if sd>0 else None,'all_quantiles':quantiles(x[:,j])})
    result['runtime_seconds']=time.time()-start
    result['environment']={'python':platform.python_version(),'numpy':np.__version__,'threads':{k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}}
    save('overlap_feasibility.json',result)
    print(json.dumps({'complete':True,'runtime_seconds':result['runtime_seconds'],'n_rows':len(a),'initiations':int(a.sum()),'propensity_quantiles':result['overall']['propensity_quantiles_all']}),flush=True)


if __name__=='__main__':main()
