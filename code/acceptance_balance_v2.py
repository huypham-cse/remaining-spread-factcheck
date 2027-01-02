"""Descriptive balance audit of frozen temporal pairs; no fitting or figure edits."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from x_experiment import Panel
from x_effects import match_features
from core import PROC
from acceptance_effects_v2 import ids_hash,write,sha
ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'artifact/work/acceptance-v2/effects-r3'
OUT=ROOT/'artifact/results/acceptance-v2/balance'
FEATURES=['log_count_now','log_count_back2','log_count_back4','log_count_back8','log_count_back16','log_count_half_age','log_followers']
META=['user_account_age_days','user_is_verified','tweet_topic_is_economy','tweet_topic_is_health','tweet_topic_is_politics','tweet_topic_is_science','user_partisan_score','user_misinfoexp_score']

def moment(x,w):
    ok=np.isfinite(x)&np.isfinite(w)&(w>0)
    if not ok.any():return None,None,0,0.
    xx,ww=x[ok],w[ok];m=float(ww@xx/ww.sum())
    return m,float(ww@((xx-m)**2)/ww.sum()),int(ok.sum()),float(ww.sum())

def compare(x,y,wx,wy):
    mx,vx,nx,sx=moment(np.asarray(x,float),np.asarray(wx,float));my,vy,ny,sy=moment(np.asarray(y,float),np.asarray(wy,float))
    sd=np.sqrt((vx+vy)/2) if vx is not None and vy is not None else None
    return {'target_mean':mx,'comparison_mean':my,'smd':float((mx-my)/sd) if sd is not None and sd>0 else None,
            'target_finite_positive_weight_n':nx,'comparison_finite_positive_weight_n':ny,'target_weight_sum':sx,'comparison_weight_sum':sy,
            'target_missing_n':int((~np.isfinite(x)).sum()),'comparison_missing_n':int((~np.isfinite(y)).sum())}

def main():
    pairfile=WORK/'primary_pairs.npz';source=Path(__file__);raw=ROOT/'artifact/data/raw/chuai_osf/tweet_feature_data.parquet'
    if not pairfile.exists():raise RuntimeError('Frozen primary pairs not yet available')
    target=OUT/'balance.json'
    if target.exists():raise RuntimeError('Refuse to overwrite earlier balance evidence')
    p=Panel();z=np.load(Path(PROC)/'x_panel.npz');cache=np.load(pairfile)
    meta=pd.read_parquet(raw,columns=['tweet_id']+META).set_index('tweet_id').reindex(z['ids'])
    result={'scope':'Descriptive matching and treated-placebo balance on frozen temporal cohort. Snapshot account/topic fields have unknown landmark timing; no exchangeability claim.',
            'binding':{str(path.relative_to(ROOT)):sha(path) for path in (source,pairfile,raw,Path(PROC)/'x_panel.npz')},'groups':{},'treated_vs_placebo':{}}
    features={};snap={};weights={}
    for tag in ('treated','placebo'):
        rows=cache[tag+'_rows'];ages=cache[tag+'_ages'];mm=cache[tag+'_matches']
        xt=match_features(p.cum0,rows,ages,p.logfol);xd=np.zeros(mm.shape+(7,))
        for k in np.unique(ages):
            ix=np.flatnonzero(ages==k)
            uniq,inv=np.unique(mm[ix].ravel(),return_inverse=True)
            xd[ix]=match_features(p.cum0,uniq,np.full(len(uniq),k),p.logfol)[inv].reshape(len(ix),20,7)
        table={name:compare(xt[:,j],xd[:,:,j].ravel(),np.ones(len(rows)),np.full(mm.size,1/20)) for j,name in enumerate(FEATURES)}
        for name in META:
            col=pd.to_numeric(meta[name],errors='coerce').to_numpy(dtype=float)
            table[name]=compare(col[rows],col[mm].ravel(),np.ones(len(rows)),np.full(mm.size,1/20))
        result['groups'][tag]={'n':len(rows),'target_ids_sha256':ids_hash(z['ids'][rows]),'matching_balance':table,
            'interpretation':'Donor moments weight each occurrence1/K, each target1; reused donors remain reused. SMD divides target-minus-donor weighted means by pooled weighted population SD.'}
        features[tag]=xt;snap[tag]=rows;weights[tag]=cache[tag+'_standard_weight']
        print('balance',tag,len(rows),flush=True)
    for subset in ['all','common_support']+[f'common_score_bin_{j+1}' for j in range(10)]:
        ww={}
        for tag in features:
            if subset=='all':ww[tag]=np.ones(len(snap[tag]))
            elif subset=='common_support':ww[tag]=weights[tag]
            else:ww[tag]=weights[tag]*(cache[tag+'_dec']==int(subset.rsplit('_',1)[1])-1)
        records={name:compare(features['treated'][:,j],features['placebo'][:,j],ww['treated'],ww['placebo']) for j,name in enumerate(FEATURES)}
        for name in META:
            col=pd.to_numeric(meta[name],errors='coerce').to_numpy(dtype=float)
            records[name]=compare(col[snap['treated']],col[snap['placebo']],ww['treated'],ww['placebo'])
        result['treated_vs_placebo'][subset]=records
    write(target,result)
    print('BALANCE COMPLETE',flush=True)
if __name__=='__main__':main()
