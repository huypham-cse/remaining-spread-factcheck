"""Retrospective full26523 lineage bridge; no fits or headline promotion."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import json,pickle,time,hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from research_recovery_v5 import CompactPanel,split_roles,strict_matches,predict_correction,write,sha,ids_hash
from revision_joint import block_contributions,range_summary
from acceptance_effects_v2 import selection
os.environ['OMP_NUM_THREADS']='1';LIMIT=threadpool_limits(limits=1)
ROOT=Path(__file__).resolve().parents[2];HANDOFF=ROOT.parents[1]
OUT=ROOT/'artifact/results/research-v5/bridge';WORK=ROOT/'artifact/work/research-v5/bridge'
OLD=ROOT/'artifact/work/revision-20261105/joint_pairs.npz';REF=ROOT/'artifact/results/revision-20261105/joint_diagnostics.json'
MODEL=ROOT/'artifact/work/research-v5/recovery/20261130/models.pkl';ROLE=ROOT/'artifact/results/research-v5/recovery/20261130/roles-before-fit.json'
PROTOCOL=HANDOFF/'revision-work/EXECUTION-v5/BRIDGE-PROTOCOL.md'
def augmented(data,bundle,name,rows,ages,mm):
    x,m,_,_=data.prefix(rows,ages);mt=predict_correction(bundle,name,x,m,ages);md=np.empty(mm.shape)
    for k in np.unique(ages):
        ix=np.flatnonzero(ages==k);u,iv=np.unique(mm[ix].ravel(),return_inverse=True);xx,xm,_,_=data.prefix(u,np.full(len(u),k))
        md[ix]=predict_correction(bundle,name,xx,xm,np.full(len(u),k))[iv].reshape(len(ix),20)
    raw=data.cum[mm,144].astype(float)-data.cum[mm,ages[:,None]].astype(float)
    return mt,raw-md
def analyze(rows,mm,obs,mt,res,scores,blocks,nblocks,draws):
    r0=mt+res.mean(1);delta=r0-obs
    if not np.isfinite(r0).all():return {'status':'unsupported_nonfinite','n':len(rows),'nonfinite_n':int((~np.isfinite(r0)).sum())},{}
    out={'status':'finite','n':len(rows),'negative_R0_n':int((r0<0).sum()),'counterfactual_sum':float(r0.sum()),'observed_sum':float(obs.sum()),
         'reduction_ratio':float(delta.sum()/r0.sum()) if r0.sum()>0 else None,'ratio_denominator_status':'supported' if r0.sum()>0 else 'unsupported','budgets':{}}
    ds={}
    for q in (.05,.1,.2):
        k=round(q*len(rows));sel={r:selection(s,q)[0] for r,s in scores.items()};out['budgets'][str(q)]={}
        for a,b in (('old_full','velocity'),('new_full','velocity'),('age_velocity','velocity'),('new_full','age_velocity')):
            w=(sel[a]-sel[b])/k;num,_=block_contributions(rows,mm,mt-obs,mt,res,w[:,None],blocks,nblocks)
            point=float(w@delta);assert np.isclose(num.sum(),point,rtol=1e-8,atol=1e-5)
            v=draws@num[:,0];rec=range_summary(point,v);rec.update(k=k,swaps_each_side=int(np.sum(w>0)))
            key=a+'-'+b;out['budgets'][str(q)][key]=rec;ds[(str(q),key)]=(point,v)
    return out,ds
def main():
    started=time.time()
    if OUT.exists():raise RuntimeError('Preserve existing bridge namespace')
    OUT.mkdir(parents=True);WORK.mkdir(parents=True,exist_ok=False)
    sources=[Path(__file__),OLD,REF,MODEL,ROLE,PROTOCOL,ROOT/'artifact/data/processed/x_panel.npz',ROOT/'artifact/code/research_recovery_v5.py',ROOT/'artifact/code/revision_joint.py',ROOT/'artifact/code/acceptance_effects_v2.py']
    write(OUT/'pre-analysis-manifest.json',{'sources':{str(p):sha(p) for p in sources},'scope':'Retrospective mechanical comparison, no fits/causal identification/promotion','split_seed':20261130,'budgets':[.05,.1,.2],'draws':2000,'draw_seed':20261201,'threads':1})
    data=CompactPanel.load();old=np.load(OLD);bundle=pickle.loads(MODEL.read_bytes())
    rows,ages,mm,obs=old['treated_rows'],old['treated_ages'],old['treated_matches'],old['treated_observed']
    assert len(rows)==26523 and np.all((ages>=8)&(ages<=132)) and np.all(data.flag[rows]<=ages)
    assert np.all(np.diff(data.ids[rows])>0);np.testing.assert_array_equal(obs,data.remaining(rows,ages))
    oldmt,oldres=old['treated_gbm_xfit_mt'],old['treated_gbm_xfit_residual'];r0=oldmt+oldres.mean(1)
    a,k=selection(old['treated_rank'],.1);b,_=selection(old['treated_velocity'],.1)
    rho=float(1-obs.sum()/r0.sum());d=float((a-b)@(r0-obs)/k);ref=json.loads(REF.read_text())['reproduction']['treated']
    if abs(rho-ref['rho'])>1e-8 or abs(d-ref['paired_top10'])>1e-6:raise RuntimeError('Old-all point gate failed')
    ordered=np.argsort(data.ids,kind='stable');valid=(data.group=='untreated')&np.isfinite(data.flag_h)&(data.flag_h>=0)&(np.maximum(1,data.flag)<=143)
    role=split_roles(ordered[valid[ordered]],20261130);record=json.loads(ROLE.read_text())
    assert all(ids_hash(data.ids[r])==record['roles'][key]['ids_sha256'] for key,r in role.items())
    overlap={name:{'unique_old_donors':int(np.isin(np.unique(mm),rr).sum()),'old_donor_occurrences':int(np.isin(mm,rr).sum())} for name,rr in role.items()}
    keep,newmm,support=strict_matches(data,role['D'],rows,ages)
    write(OUT/'membership-support.json',{'original_n':26523,'original_ids_sha256':ids_hash(data.ids[rows]),'new_support':support,'old_donor_role_overlap':overlap,
        'old_all_reproduction':{'rho':rho,'D_top10':d,'rho_absolute_error':abs(rho-ref['rho']),'D_absolute_error':abs(d-ref['paired_top10'])},
        'new_role_counts':{key:len(r) for key,r in role.items()},'mechanical_oldmatch_does_not_inherit_donor_role_independence':True})
    np.savez_compressed(WORK/'new-matches.npz',rows=rows[keep],ages=ages[keep],matches=newmm)
    x,_,vel,_=data.prefix(rows,ages);scores={'old_full':old['treated_rank'],'velocity':vel,'new_full':bundle['ranking']['full_history'].predict(x),'age_velocity':bundle['ranking']['age_velocity'].predict(x[:,[1,3]])}
    _,blocks=np.unique(data.created//(7*86400),return_inverse=True);nblocks=int(blocks.max()+1)
    active=np.unique(blocks[np.r_[rows,mm.ravel(),newmm.ravel()]]);rng=np.random.default_rng(20261201);draws=np.zeros((2000,nblocks))
    for j in range(2000):draws[j,active]=np.bincount(rng.integers(0,len(active),len(active)),minlength=len(active))
    result={'old_all':analyze(rows,mm,obs,oldmt,oldres,scores,blocks,nblocks,draws)[0],
            'old_common':analyze(rows[keep],mm[keep],obs[keep],oldmt[keep],oldres[keep],{r:s[keep] for r,s in scores.items()},blocks,nblocks,draws)[0],
            'oldmatches_newcorrection':{},'newmatches_newcorrection':{},'direct_matching_component':{},'scope':'Retrospective fullpool mechanical bridge, conditional ranges only; no new headline primary/identification claim'}
    private={}
    for name in ('plain','log_gbm','linear','poisson'):
        mo,ro=augmented(data,bundle,name,rows[keep],ages[keep],mm[keep]);mn,rn=augmented(data,bundle,name,rows[keep],ages[keep],newmm)
        so,do=analyze(rows[keep],mm[keep],obs[keep],mo,ro,{r:s[keep] for r,s in scores.items()},blocks,nblocks,draws)
        sn,dn=analyze(rows[keep],newmm,obs[keep],mn,rn,{r:s[keep] for r,s in scores.items()},blocks,nblocks,draws)
        result['oldmatches_newcorrection'][name]=so;result['newmatches_newcorrection'][name]=sn
        result['direct_matching_component'][name]={q:{pair:range_summary(dn[(q,pair)][0]-do[(q,pair)][0],dn[(q,pair)][1]-do[(q,pair)][1]) for qq,pair in do if qq==q and (q,pair) in dn} for q in ('0.05','0.1','0.2')} if do and dn else {'status':'unsupported_nonfinite'}
        # Persist every signed ingredient privately for independent reconstruction.
        private[name+'_old_mt']=mo;private[name+'_old_res']=ro;private[name+'_new_mt']=mn;private[name+'_new_res']=rn
    np.savez_compressed(WORK/'outcome-components.npz',**private)
    result.update(wall_seconds=time.time()-started,new_fits=0,retained_n=len(keep),original_n=26523,known_truth_poisson_instability_disclosed=True)
    write(OUT/'summary.json',result);print('BRIDGE COMPLETE',len(keep),round(time.time()-started),flush=True)
if __name__=='__main__':main()
