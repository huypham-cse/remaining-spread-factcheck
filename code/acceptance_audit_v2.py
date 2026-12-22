"""Exploratory v2 diagnosis from existing private pairs; no manuscript/figure edits.

This does not fit/select a model or produce a new confidence interval. Calibration
moments concern the existing held-out untreated pseudo-age sample and matched
donor slots; they are not validation on a previously untouched dataset.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'artifact/work/revision-20261105'
OUT=ROOT/'artifact/results/acceptance-v2'


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()


def calibration(y,pred):
    y,pred=np.asarray(y,float),np.asarray(pred,float)
    error=pred-y
    absolute=np.abs(error).ravel();n=len(absolute);k=max(1,int(np.ceil(.01*n)))
    return {'n':int(y.size),'mean_observed':float(y.mean()),'mean_prediction':float(pred.mean()),
            'relative_mean_bias_vs_observed':float(error.sum()/y.sum()) if y.sum()>0 else None,
            'rmse_count':float(np.sqrt(np.mean(error**2))),'mae_count':float(np.mean(absolute)),
            'negative_predictions':int((pred<0).sum()),
            'prediction_quantiles':np.quantile(pred,[0,.5,.9,.99,1]).tolist(),
            'largest_one_percent_share_of_absolute_error':float(np.sort(absolute)[-k:].sum()/absolute.sum()) if absolute.sum()>0 else 0.0}


def policy_decomposition(observed,donor_outcome,mt,residual,weights):
    md=donor_outcome-residual
    terms={'observed':float(-weights@observed),
           'donor_mean_outcome':float(weights@donor_outcome.mean(1)),
           'target_correction':float(weights@mt),
           'donor_correction':float(-weights@md.mean(1))}
    r0=mt+residual.mean(1)
    contributions=weights*(r0-observed)
    direct=float(contributions.sum());reconstructed=sum(terms.values())
    assert np.isclose(direct,reconstructed,rtol=1e-9,atol=1e-8),(direct,reconstructed)
    absolute=np.sort(np.abs(contributions));total=float(absolute.sum());k=max(1,int(np.ceil(.01*len(weights))))
    return {'fixed_top10_gap_reposts':direct,'components_reposts':terms,
            'reconstruction_absolute_error':abs(direct-reconstructed),
            'sum_absolute_policy_contributions':total,
            'largest_ten_share_of_absolute_contributions':float(absolute[-10:].sum()/total) if total else 0.,
            'largest_one_percent_share_of_absolute_contributions':float(absolute[-k:].sum()/total) if total else 0.,
            'counterfactual_negative_count':int((r0<0).sum()),
            'reduction_ratio_of_sums':float(1-observed.sum()/r0.sum()) if r0.sum()>0 else None}


def main():
    z=dict(np.load(WORK/'joint_pairs.npz'));meta=json.loads((WORK/'cache_binding.json').read_text())
    for name,expected in meta['binding'].items():assert sha(ROOT/name)==expected,name
    result={'design':'Exploratory cached-pair decomposition; rankings/selections/matches fixed. No model selection, fitting, inference coverage claim or manuscript edit.',
            'untreated_calibration_scope':'Existing H2 placebo pseudo-age sample is outside forecast training; it has already been examined. Donor-slot metrics weight donor reuse; they are not independent observations.',
            'groups':{}}
    for tag in ('treated','placebo'):
        y=z[tag+'_observed'];n=len(y);k=round(.1*n)
        a=np.argsort(-z[tag+'_rank'],kind='stable')[:k];b=np.argsort(-z[tag+'_velocity'],kind='stable')[:k]
        w=np.zeros(n);w[a]+=1/k;w[b]-=1/k
        raw_donor=z[tag+'_plain_H2_residual']
        models={}
        for correction in ('gbm_xfit','gbm','linear','plain_H2'):
            mt=z[tag+'_'+correction+'_mt'];residual=z[tag+'_'+correction+'_residual']
            models[correction]=policy_decomposition(y,raw_donor,mt,residual,w)
            if tag=='placebo' and correction!='plain_H2':
                models[correction]['raw_forecast_calibration']=calibration(y,mt)
                models[correction]['raw_forecast_calibration_by_display_age']={}
                for lo,hi in [(2,6),(6,12),(12,24),(24,33.25)]:
                    keep=(z[tag+'_ages']/4>=lo)&(z[tag+'_ages']/4<hi)
                    models[correction]['raw_forecast_calibration_by_display_age'][f'{lo}_{hi}h']=calibration(y[keep],mt[keep])
                models[correction]['donor_slot_forecast_calibration']=calibration(raw_donor.ravel(),(raw_donor-residual).ravel())
        result['groups'][tag]={'n':n,'n_selected_original':k,'n_in_policy_symmetric_difference':int((w!=0).sum()),'models':models}
    panel=np.load(ROOT/'artifact/data/processed/x_panel.npz')
    created,flag,group=panel['created_s'],panel['flag_h'],panel['group']
    start=np.datetime64('2024-01-01').astype('datetime64[s]').astype(np.int64)
    keep=np.isfinite(flag)&(flag<36)&(created>=start)&np.isin(group,['treated','untreated'])
    boundary=(created%900)==0
    result['queue_boundary_audit']={'n':int(keep.sum()),'posts_created_exactly_on_epoch_boundary':int((keep&boundary).sum()),
        'treated_boundary':int((keep&boundary&(group=='treated')).sum()),'untreated_boundary':int((keep&boundary&(group=='untreated')).sum()),
        'scope':'Counts of potentially affected posts, not actual service decisions or queue-value changes; benchmark not rerun.'}
    result['provenance']={'script_sha256':sha(Path(__file__)),'private_pairs_sha256':sha(WORK/'joint_pairs.npz'),
        'fitting_environment':meta['fitting_environment'],'original_cache_bindings':meta['binding']}
    OUT.mkdir(exist_ok=True)
    (OUT/'estimator_diagnosis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for tag,v in result['groups'].items():
        print(tag,{m:{'gap':round(r['fixed_top10_gap_reposts'],3),'terms':{k:round(x,3) for k,x in r['components_reposts'].items()},'top1pct_abs_share':round(r['largest_one_percent_share_of_absolute_contributions'],3)} for m,r in v['models'].items()})
    print('queue',result['queue_boundary_audit'])


if __name__=='__main__':main()
