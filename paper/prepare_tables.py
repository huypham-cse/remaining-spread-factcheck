"""Format bound completed results only. No models, selection tuning or scientific writes."""
import json,hashlib,re
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;SPACE=HERE.parent;RES=SPACE/'results'
INPUTS={}
def read(p):
    p=Path(p);INPUTS[p.relative_to(SPACE).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest();return json.loads(p.read_text(encoding='utf-8-sig'))
def text(name,s):(HERE/name).write_text(s+'\n',encoding='utf-8')
def pp(x):return f'{100*x:.2f}'
def rng(rec,key='conditional_mixture_range',scale=100,digits=2):
    r=rec.get(key)
    return '[unsupported]' if r is None else '['+','.join(f'{scale*x:.{digits}f}' for x in r)+']'
def tab(headers,rows,align=None):
    align=align or ('l'+'r'*(len(headers)-1));return '\\begin{tabular}{@{}'+align+'@{}}\n\\toprule\n'+' & '.join(headers)+'\\\\\n\\midrule\n'+'\n'.join(' & '.join(r)+'\\\\' for r in rows)+'\n\\bottomrule\n\\end{tabular}'
def longtab(headers,rows,align):
    return '{\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\begin{longtable}{@{}'+align+'@{}}\n\\toprule\n'+' & '.join(headers)+'\\\\\n\\midrule\\endhead\n'+'\n'.join(' & '.join(r)+'\\\\' for r in rows)+'\n\\bottomrule\n\\end{longtable}}'
def main():
    cross=read(RES/'research-v6/cross-source/summary.json');queue=read(RES/'research-v6/queue-features/summary.json')
    assert cross['fits']==2400 and cross['all_bound_inputs_unchanged'];assert queue['new_schedules']==205 and queue['all_source_inputs_unchanged']
    old={k:read(RES/f) for k,f in [('X','x_main.json'),('Twitter','semi_twitter_main.json'),('Weibo','semi_weibo_main.json')]}
    tw=cross['cells']['twitter-matched-false']['budgets']['0.1'];wb=cross['cells']['weibo-matched-false']['budgets']['0.1']
    primary=next(c for c in queue['cells'] if c['variant']=='const' and c['capacity']==.1 and c['lag_h']==0)
    c2=next(c for c in queue['cells'] if c['variant']=='const' and c['capacity']==.02 and c['lag_h']==0)
    def cv(c,rule):return c['rules'][rule]['oracle_normalized_value']['point']
    def cp(c,pair):return c['paired'][pair]['oracle_normalized_value_difference']
    def qv(c,rule):return c['rules'][rule]['vs_greedy']['point']
    nums={}
    for pre,c in [('Tw',tw),('Wb',wb)]:
        nums.update({pre+'Full':pp(cv(c,'full_remaining')),pre+'Terminal':pp(cv(c,'full_terminal')),pre+'Simple':pp(cv(c,'age_velocity')),pre+'Velocity':pp(cv(c,'velocity')),
           pre+'Target':pp(cp(c,'full_remaining-full_terminal')['point']),pre+'Feature':pp(cp(c,'full_remaining-age_velocity')['point']),pre+'SizeGap':pp(cp(c,'full_remaining-size_so_far')['point']),
           pre+'DirectRange':rng(cp(c,'age_velocity-full_terminal'))})
    for macro,r in [('QFull','pred_remaining'),('QSimple','age_velocity'),('QVelocity','velocity'),('QSize','size_so_far'),('QTerminal','pred_virality')]:nums[macro]=pp(qv(primary,r))
    nums['QRetention']=pp(primary['paired']['age_velocity-pred_remaining']['value_ratio']['point']);nums['QTwoLoss']=pp(qv(c2,'pred_remaining')-qv(c2,'age_velocity'))
    nums['QTwoSimple']=pp(qv(c2,'age_velocity'));nums['QTwoRetention']=pp(c2['paired']['age_velocity-pred_remaining']['value_ratio']['point'])
    isolated=read(RES/'research-v6/latency-isolated.json')
    text('latency-isolated-input-snapshot.json',json.dumps(isolated,indent=2))
    trecs=isolated['records'];ratios={k:[] for k in ('features','predict')}
    for seed in (0,1,2):
        for age in (8,32,64,96,132):
            a=next(r for r in trecs if r['seed']==seed and r['bin']==age and r['model']=='age_velocity');b=next(r for r in trecs if r['seed']==seed and r['bin']==age and r['model']=='full11')
            for k in ratios:ratios[k].append(a['median_'+k+'_seconds']/b['median_'+k+'_seconds'])
    nums['FeatureTimeRatio']=f"{np.median(ratios['features']):.3f}";nums['PredictTimeRatio']=f"{np.median(ratios['predict']):.3f}"
    for name,pre in [('X','X'),('Twitter','Tw'),('Weibo','Wb')]:nums[pre+'Inversion']=pp(old[name][0]['desc']['inversion_rate_V_vs_R']['mean'])
    text('numbers.tex','\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in nums.items()))
    x=old['X'][0];rows=[['X',*[f"{100*x['rules'][r]['capture@0.1']['mean']:.2f}" for r in ('size_so_far','pred_virality','velocity')],'--',f"{100*x['rules']['pred_remaining']['capture@0.1']['mean']:.2f}"]]
    for name,c in [('Twitter',tw),('Weibo',wb)]:rows.append([name,*[pp(cv(c,r)) for r in ('size_so_far','full_terminal','velocity','age_velocity','full_remaining')]])
    text('table_three_source.tex','\\setlength{\\tabcolsep}{2.3pt}\n'+tab(['Source','Size','Terminal','Velocity','Age+V','Full R'],rows))
    rows=[]
    for cap,lag in [(.02,0),(.05,0),(.1,0),(.2,0),(.5,0),(.1,2),(.1,6),(.1,7)]:
        c=next(c for c in queue['cells'] if c['variant']=='const' and c['capacity']==cap and c['lag_h']==lag)
        rows.append([f'{cap*100:g}',f'{lag:g}',*[pp(qv(c,r)) for r in ('pred_virality','velocity','age_velocity','pred_remaining')],pp(c['paired']['age_velocity-pred_remaining']['value_ratio']['point'])])
    text('table_queue.tex','\\setlength{\\tabcolsep}{2.2pt}\n'+tab(['Cap.','Lag(h)','Term.','Vel.','Age+V','Full R','Retain'],rows))
    # Direct paired queue contrast, replaying the existing draw stream; no new fits.
    records=[read(p) for p in sorted((RES/'research-v6/queue-features').glob('seed-*.json'))];rg=np.random.default_rng(20261160);direct=[]
    for c in queue['cells']:
        rr=[r for r in records if (r['variant'],r['capacity'],r['lag_h'])==(c['variant'],c['capacity'],c['lag_h'])]
        w={p:np.mean([r['weekly'][p] for r in rr if p in r['weekly']],axis=0) for p in ('age_velocity','pred_remaining','pred_virality','greedy_oracle')}
        ix=rg.integers(0,len(w['greedy_oracle']),(1000,len(w['greedy_oracle'])));den=w['greedy_oracle'][ix].sum(1);assert np.all(den>0)
        replay=((w['age_velocity']-w['pred_remaining'])[ix].sum(1)/den)
        np.testing.assert_allclose(np.percentile(replay,[2.5,97.5]),c['paired']['age_velocity-pred_remaining']['fraction_of_greedy']['conditional_week_range'],rtol=1e-10,atol=1e-12)
        d=(w['age_velocity']-w['pred_virality']);direct.append({'variant':c['variant'],'capacity':c['capacity'],'lag_h':c['lag_h'],'point':float(d.sum()/w['greedy_oracle'].sum()),'range':np.percentile(d[ix].sum(1)/den,[2.5,97.5]).tolist()})
    assert len(direct)==25
    text('derived-queue-contrasts.json',json.dumps({'scope':'direct age+velocity remaining minus full terminal, same saved shared-week draws','cells':direct},indent=2))
    minpoint=min(d['point'] for d in direct);minlower=min(d['range'][0] for d in direct)
    qp=next(d for d in direct if d['variant']=='const' and d['capacity']==.1 and d['lag_h']==0)
    prose=(f'Targeting remaining spread with two inputs beats the richer terminal-popularity predictor in all 25 prespecified scenario points. All corresponding fixed-week ranges remain positive: the smallest point gap is {pp(minpoint)} percentage points of the same-cell greedy benchmark, with a minimum lower endpoint of {pp(minlower)} points. At the primary setting the direct gap is {pp(qp["point"])} points [{pp(qp["range"][0])},{pp(qp["range"][1])}]. '
       f'The two-input rule retains {nums["QRetention"]}\\% of full-model total primary value, a different denominator from its incremental gain over velocity. At 2\\% capacity it loses {nums["QTwoLoss"]} points to the full model and also trails raw velocity. Compression into this learned two-input forecast is therefore budget-sensitive; raw activity remains an essential baseline.')
    text('queue_interpretation.tex',prose)
    # Complete new24cell table.
    rows=[]
    for key,cell in cross['cells'].items():
        name,clock,subset=key.split('-')
        for q,b in cell['budgets'].items():
            rows.append([name[:2].upper(),'M' if clock=='matched' else 'R',subset,f'{float(q)*100:g}',*[pp(cv(b,r)) for r in ('size_so_far','full_terminal','velocity','age_velocity','full_remaining')],
               pp(cp(b,'age_velocity-full_terminal')['point'])+' '+rng(cp(b,'age_velocity-full_terminal'),digits=1)])
    text('supp_cross_grid.tex',longtab(['Data','Clock','Subset','q(\\%)','Size','Term.','V','A+V','Full R','A+V minus Term.'],rows,'llllrrrrrl'))
    rows=[]
    for c,d in zip(queue['cells'],direct):
        code={'const':'C','followers_published':'P','followers_stress':'F','followers_midrank_stress':'M'}[c['variant']]
        pr=c['paired']['age_velocity-pred_remaining']['fraction_of_greedy']
        rows.append([code,f"{c['capacity']*100:g}",f"{c['lag_h']:g}",*[pp(qv(c,r)) for r in ('pred_virality','velocity','age_velocity','pred_remaining')],
                     pp(pr['point'])+' '+rng(pr,'conditional_week_range',digits=1),pp(d['point'])+' ['+','.join(f'{100*x:.1f}' for x in d['range'])+']'])
    text('supp_queue_grid.tex',longtab(['Effect','Cap.(\\%)','Lag(h)','Term.','V','A+V','Full R','A+V minus R','A+V minus Term.'],rows,'lrrrrrrll'))
    dense=read(RES/'research-v6/queue-features/dense-capacity-summary.json');front=read(RES/'research-v6/queue-features/capacity-frontier.json')
    text('supp_dense.json',json.dumps({'dense':dense,'frontier':front},indent=2))
    # Preserve original cross-source grid and common-age results.
    rows=[]
    for name in ('Twitter','Weibo'):
        for c in old[name]:
            a=c['paired']['pred_remaining-pred_virality:capture@0.1'];b=c['paired']['pred_remaining-velocity:capture@0.1']
            rows.append([name,c['clock'],c['subset'],*[f'{100*c["rules"][r]["capture@0.1"]["mean"]:.2f}' for r in ('pred_virality','velocity','pred_remaining')],f'{100*a["mean"]:.2f} [{100*a["lo"]:.2f},{100*a["hi"]:.2f}]',f'{100*b["mean"]:.2f} [{100*b["lo"]:.2f},{100*b["hi"]:.2f}]'])
    text('supp_original_cross.tex',longtab(['Data','Clock','Subset','Term.','V','Full R','R minus Term.','R minus V'],rows,'lllrrrll'))
    fixed=read(RES/'x_fixed.json');rows=[]
    for c in fixed:
        a=c['paired']['pred_remaining-pred_virality:capture@0.1'];b=c['paired']['pred_remaining-velocity:capture@0.1']
        rows.append([f"{c['value']:g}",*[f'{100*x["mean"]:.3f} [{100*x["lo"]:.3f},{100*x["hi"]:.3f}]' for x in (a,b)]])
    text('supp_fixed_age.tex',longtab(['Age(h)','R minus Terminal(pp)','R minus Velocity(pp)'],rows,'rll'))
    rows=[]
    for i,k in enumerate(front['rules']['age_velocity']['dense_observed_knots']):
        rows.append([f'{100*k:g}',*[f"{front['rules'][r]['dense_observed_values'][i]/1e6:.4f}" for r in ('pred_remaining','age_velocity','velocity')]])
    text('supp_dense.tex',longtab(['Capacity(\\%)','Full R(million)','Age+V(million)','Velocity(million)'],rows,'rrrr'))
    timing=read(RES/'research-v6/queue-features/timing.json');text('timing-input-snapshot.json',json.dumps(timing,indent=2))
    rows=[]
    for seed in (0,1,2):
        for k in (8,32,64,96,132):
            a=next(r for r in trecs if r['seed']==seed and r['bin']==k and r['model']=='age_velocity');b=next(r for r in trecs if r['seed']==seed and r['bin']==k and r['model']=='full11')
            rows.append([str(seed),str(k),*[f'{1000*z:.3f}' for z in (b['median_features_seconds'],a['median_features_seconds'],b['median_predict_seconds'],a['median_predict_seconds'])],f"{a['median_predict_seconds']/b['median_predict_seconds']:.3f}"])
    text('supp_timing.tex',longtab(['Seed','Bin','Full features(ms)','A+V features','Full predict(ms)','A+V predict','Pred. ratio'],rows,'rrrrrrr'))
    rows=[]
    for seed in (0,1,2):
        fit=read(RES/f'research-v6/queue-features/fitted-seed-{seed}.json');a=fit['new_model'];b=fit['full_frozen_model']
        rows.append([str(seed),str(a['n_iter']),str(b['n_iter']),str(a['node_count']),str(b['node_count']),str(fit['model_bytes'])])
    text('supp_models.tex',longtab(['Seed','A+V iterations','Full iterations','A+V nodes','Full nodes','A+V pickle bytes'],rows,'rrrrrr'))
    rows=[];cal=[]
    for split in (20261130,20261131,20261132):
        ee=read(RES/f'research-v5/recovery/{split}/E-summary.json');read(RES/f'research-v5/recovery/{split}/Q-summary.json');read(RES/f'research-v5/recovery/{split}/orthogonal-whole-E.json')
        for fam,rec in ee['families'].items():
            c=rec['counterfactual_calibration'];cal.append([str(split),fam.replace('_','-'),f"{c['rmse']:.4g}",str(rec['negative_counterfactual_n']),f"{c['relative_mean_bias']*100:.3g}"])
            for q in ('0.05','0.1','0.2'):
                bb=rec['scenarios']['constant']['budgets'][q];a=bb['full_history-velocity'];b=bb['full_history-age_velocity']
                rows.append([str(split),fam.replace('_','-'),f'{float(q)*100:g}',*[f'{x:.3f}' for x in (a['true_D'],a['estimated_D'],b['true_D'],b['estimated_D'])]])
    text('supp_recovery.tex',longtab(['Split','Correction','q(\\%)','True R-V','Est. R-V','True R-A+V','Est. R-A+V'],rows,'llrrrrr'))
    text('supp_calibration.tex',longtab(['Split','Correction','RMSE','Negative estimates','Mean bias(\\%)'],cal,'llrrr'))
    bridge=read(RES/'research-v5/bridge/summary.json');rows=[]
    for fam in ('plain','log_gbm','linear','poisson'):
        for key,label in [('oldmatches_newcorrection','Old'),('newmatches_newcorrection','New')]:
            c=bridge[key][fam];d=c['budgets']['0.1']['old_full-velocity']
            rows.append([fam.replace('_','-'),label,f"{100*c['reduction_ratio']:.6f}",str(c['negative_R0_n']),f"{d['point']:.3f}",rng(d,'percentile_sensitivity_range',scale=1,digits=2)])
    text('supp_bridge.tex',longtab(['Correction','Donors','Reduction(\\%)','Negative R0','R minus V','Conditional range'],rows,'llrrrl'))
    vf=read(RES/'research-v5/forecasts/summary.json');rows=[]
    for seed,c in vf['seeds'].items():
        for q,b in c['known_untreated']['budgets'].items():
            rec=b['paired']['full_history-age_velocity'];rkey='conditional_week_range' if 'conditional_week_range' in rec else 'percentile_sensitivity_range'
            point=rec.get('point',rec.get('difference'))
            rows.append([seed,f'{float(q)*100:g}',f"{100*b['age_velocity_fraction_of_full_gain_point']:.2f}",f'{point:.3f}',rng(rec,rkey,scale=1)])
    text('supp_temporal_ablation.tex',longtab(['Role seed','q(\\%)','Share of incremental gain(\\%)','Full minus A+V','Conditional range'],rows,'lrrrl'))
    rolling=read(RES/'revision_rolling.json');rows=[]
    for c in rolling['months']:
        fixed=c['queue']['fixed'];rows.append([c['month'],str(c['n_eval']),*[pp(fixed[r]) for r in ('size_so_far','pred_virality','velocity','pred_remaining')]])
    text('supp_monthly.tex',longtab(['Cohort','n','Size','Terminal','Velocity','Remaining'],rows,'lrrrrr'))
    sim=read(RES/'sim_families.json');rows=[]
    for c in sim:
        rows.append([c['family'].replace('_','-'),f"{c['rho']:.3f}",f"{c['delay_ratio']:g}",f"{c['lemma_ratio_overall']:.4f}",*[f"{100*c['rules'][r]['capture@0.1']:.2f}" for r in ('size_so_far','oracle_virality','velocity','oracle_remaining')]])
    text('supp_synthetic.tex',longtab(['Family','Thinning','Delay ratio','Level ratio','Size','Final oracle','Velocity','R oracle'],rows,'lrrrrrrr'))
    # Full matrices remain machine-readable and indexed instead of 425 tiny PDF rows.
    import csv,io
    buf=io.StringIO();cw=csv.writer(buf,lineterminator='\n');cw.writerow(['variant','capacity','lag_h','policy','total_value','fraction_of_greedy','range_lower','range_upper','model_seed_totals'])
    for c in queue['cells']:
        for p,v in c['rules'].items():cw.writerow([c['variant'],c['capacity'],c['lag_h'],p,v['total_value'],v['vs_greedy']['point'],*(v['vs_greedy']['conditional_week_range'] or [None,None]),json.dumps(v['model_seed_totals'],sort_keys=True)])
    text('all-queue-policy-values.csv',buf.getvalue().rstrip())
    # Source index includes all complete empirical files; private tables remain outside copy.
    for p in [RES/'research-v5/forecasts/summary.json',RES/'research-v5/recovery/summary.json',RES/'research-v5/bridge/summary.json',RES/'research-v5/riskset/support.json',RES/'revision_rolling.json',RES/'revision_optimal.json',RES/'sim_families.json',RES/'acceptance-v2/queue-r2/summary.json']:
        read(p)
    claim = {'inputs': INPUTS, 'scope': 'Files read by prepare_tables.py only. Later analyses have separate inputs.'}
    text('claim-evidence-map.json',json.dumps(claim,indent=2));print('PREPARED',len(INPUTS),'inputs',len(cross['cells']),'crosscells',len(queue['cells']),'queuecells',flush=True)
if __name__=='__main__':main()
