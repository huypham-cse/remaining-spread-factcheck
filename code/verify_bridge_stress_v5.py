"""Owner's separate replay of new bridge/stress outputs; no refits or new schedules."""
import json,pickle,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from research_recovery_v5 import CompactPanel,write,sha
import research_bridge_v5 as b
import research_queue_stress_v5 as s
ROOT=b.ROOT;OUT=ROOT/'artifact/results/research-v5'
def main():
    dest=OUT/'bridge-stress-verification.json'
    if dest.exists():raise RuntimeError('Preserve previous verification')
    checks=[];largest=0.
    def close(x,y,label):
        nonlocal largest
        x=np.asarray(x,float);y=np.asarray(y,float);err=float(np.max(np.abs(x-y)/np.maximum(1.,np.maximum(abs(x),abs(y)))))
        largest=max(largest,err)
        if err>1e-8:raise AssertionError((label,err))
        checks.append(label)
    manifest=json.loads((OUT/'bridge/pre-analysis-manifest.json').read_text())
    for p,h in manifest['sources'].items():assert sha(Path(p))==h
    checks.append('all bridge source/input/protocol bindings unchanged')
    data=CompactPanel.load();old=np.load(b.OLD);new=np.load(b.WORK/'new-matches.npz');priv=np.load(b.WORK/'outcome-components.npz');bundle=pickle.loads(b.MODEL.read_bytes())
    result=json.loads((OUT/'bridge/summary.json').read_text());support=json.loads((OUT/'bridge/membership-support.json').read_text())
    rows=old['treated_rows'];ages=old['treated_ages'];mm=old['treated_matches'];obs=old['treated_observed']
    assert len(rows)==26523;np.testing.assert_array_equal(rows,new['rows']);np.testing.assert_array_equal(ages,new['ages'])
    np.testing.assert_array_equal(obs,data.remaining(rows,ages));assert not np.any(new['matches']==rows[:,None])
    close(old['treated_velocity'],data.prefix(rows,ages)[2],'original saved velocity equals new prefix velocity')
    pool=np.argsort(data.ids,kind='stable');eligible=(data.group=='untreated')&np.isfinite(data.flag_h)&(data.flag_h>=0)&(np.maximum(1,data.flag)<=143)
    roles=b.split_roles(pool[eligible[pool]],20261130);assert np.isin(new['matches'],roles['D']).all()
    assert (data.flag[new['matches']]<=ages[:,None]).all()
    assert (abs(data.created[new['matches']]-data.created[rows,None])<=28*86400).all()
    checks.append('all 26523 identities/ages/observed outcomes and all new donors obey D/calendar/flag/no-self rules')
    ix=np.linspace(0,len(rows)-1,25,dtype=int);keep,recomputed,audit=b.strict_matches(data,roles['D'],rows[ix],ages[ix])
    assert len(keep)==len(ix);np.testing.assert_array_equal(recomputed,new['matches'][ix]);checks.append('25 deterministic fresh strict-match subset replay')
    x,_,v,_=data.prefix(rows,ages)
    scores={'old_full':old['treated_rank'],'velocity':v,'new_full':bundle['ranking']['full_history'].predict(x),'age_velocity':bundle['ranking']['age_velocity'].predict(x[:,[1,3]])}
    _,blocks=np.unique(data.created//(7*86400),return_inverse=True);nb=int(blocks.max()+1);active=np.unique(blocks[np.r_[rows,mm.ravel(),new['matches'].ravel()]])
    rng=np.random.default_rng(20261201);draws=np.zeros((2000,nb))
    for j in range(2000):draws[j,active]=np.bincount(rng.integers(0,len(active),len(active)),minlength=len(active))
    scenes=[('old_all',None,mm,old['treated_gbm_xfit_mt'],old['treated_gbm_xfit_residual'])]
    for fam in ('plain','log_gbm','linear','poisson'):
        for mode,matched in [('old',mm),('new',new['matches'])]:
            scenes.append(('oldmatches_newcorrection' if mode=='old' else 'newmatches_newcorrection',fam,matched,priv[fam+'_'+mode+'_mt'],priv[fam+'_'+mode+'_res']))
    saved_draws={}
    for stage,fam,matched,mt,res in scenes:
        got=result[stage] if fam is None else result[stage][fam]
        r0=mt+res.mean(1);delta=r0-obs
        close(r0.sum(),got['counterfactual_sum'],stage+str(fam)+' signed counterfactual sum')
        close(delta.sum()/r0.sum(),got['reduction_ratio'],stage+str(fam)+' ratio')
        assert int((r0<0).sum())==got['negative_R0_n']
        sd={}
        for q in (.05,.1,.2):
            sels={r:b.selection(sco,q)[0] for r,sco in scores.items()};k=round(q*len(rows))
            for p,rec in got['budgets'][str(q)].items():
                left,right=p.split('-');w=(sels[left]-sels[right])/k
                point=float(w@delta);close(point,rec['point'],stage+str(fam)+str(q)+p+' point')
                num,_=b.block_contributions(rows,matched,mt-obs,mt,res,w[:,None],blocks,nb)
                d=draws@num[:,0];close(np.percentile(d,[2.5,97.5]),rec['percentile_sensitivity_range'],stage+str(fam)+str(q)+p+' all2000draw range')
                sd[(str(q),p)]=(point,d)
        saved_draws[(stage,fam)]=sd
    for fam,byq in result['direct_matching_component'].items():
        for q,byname in byq.items():
            assert len(byname)==4
            for p,rec in byname.items():
                a=saved_draws[('oldmatches_newcorrection',fam)][(q,p)];z=saved_draws[('newmatches_newcorrection',fam)][(q,p)]
                close(z[0]-a[0],rec['point'],fam+q+p+' direct paired matching point')
                close(np.percentile(z[1]-a[1],[2.5,97.5]),rec['percentile_sensitivity_range'],fam+q+p+' direct paired matching range')
    # All supported targets retained, so old_common must reproduce old_all.
    assert result['old_common']==result['old_all'];checks.append('old_common and old_all identical with zero support loss')
    del data,bundle,priv,x
    manifest=json.loads((OUT/'stress/manifest.json').read_text())
    for p,h in manifest['source_input_hashes'].items():assert sha(s.q.ROOT/p)==h
    hashes=json.loads((OUT/'stress/output_hashes.json').read_text())['files']
    for p,h in hashes.items():assert sha(OUT/'stress'/p)==h
    checks.append('all stress source/input/output hashes unchanged')
    z=np.load(ROOT/'artifact/data/processed/x_panel.npz');ids=z['ids'];f=z['followers'].astype(float);assignment=np.load(s.WORK/'rho_assignment.npz');order=np.argsort(ids);pos=np.searchsorted(ids[order],assignment['ids']);idx=order[pos]
    np.testing.assert_array_equal(ids[idx],assignment['ids']);expected=.60-.50*((rankdata(f[idx],method='average')-.5)/len(idx))
    close(expected,assignment['midrank_rho'],'every stress effect assignment from panel follower ranks')
    assert s.assignment_hash(assignment['ids'],expected)==manifest['assignment']['new_midrank_id_rho_sha256']
    summary=json.loads((OUT/'stress/summary.json').read_text());paired=json.loads((OUT/'stress/paired_scenario_comparison.json').read_text())
    runs=[json.loads(p.read_text()) for p in (OUT/'stress').glob('seed-*-capacity-*.json')]
    assert len(runs)==15 and sum(len(r['policy_seconds']) for r in runs)==120
    for cell,pcell in zip(summary['cells'],paired['cells']):
        cap=cell['capacity'];rr=[r for r in runs if r['capacity']==cap]
        totals={p:float(np.mean([np.sum(r['weekly'][p]) for r in rr if p in r['weekly']])) for p in cell['rules']}
        for p,rec in cell['rules'].items():
            close(totals[p],rec['total_value'],str(cap)+p+' weekly-to-total')
            close(totals[p]/totals['greedy_oracle'],rec['vs_greedy'],str(cap)+p+' own-scenario greedy fraction')
        for p,rec in pcell['policies'].items():close(totals[p],rec['new_value'],str(cap)+p+' paired scenario new total')
    assert summary['original_archive_failed_checks_retained']==50 and summary['archive_promotion_gate_remains_failed']
    write(dest,{'passed':True,'checks_n':len(checks),'checks':checks,'maximum_relative_discrepancy':largest,'new_fits':0,'new_queue_schedules':0,
       'reviewer':'Internal numerical replay by the original team. No independent review.','scope':'bridge all point/range/direct-component replay; 25 match subset; stress bindings/all assignments/all weekly aggregates, no full schedule rerun'})
    print('VERIFIED',len(checks),'max relative discrepancy',largest,flush=True)
if __name__=='__main__':main()
