"""Checks completed computation and lineage, separately from scientific support."""
import json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifact/results/acceptance-v2'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def main():
    checks=[]
    def check(name,ok):
        checks.append({'check':name,'passed':bool(ok)})
        if not ok:raise AssertionError(name)
    r=read(OUT/'effects/summary.json');seeds=r['seeds']
    check('all six fixed seeds',set(seeds)==set(map(str,(20261106,20261111,20261112,20261113,20261114,20261115))))
    manifest=read(OUT/'effects/execution_manifest.json')
    for name,expected in manifest['source_hashes'].items():
        p=Path(name);p=p if p.is_absolute() else ROOT/p
        check('effect binding '+name,sha(p)==expected)
    check('all seeds same source binding',all(v['binding']==manifest['signature'] for v in seeds.values()))
    primary=seeds['20261106'];pairs=np.load(ROOT/'artifact/work/acceptance-v2/effects-r3/primary_pairs.npz')
    for tag in ('treated','placebo'):
        check(tag+' full temporal cohort',len(pairs[tag+'_rows'])==12366)
        for name in ('log_gbm','linear','poisson'):
            delta=pairs[tag+'_'+name+'_mt']+pairs[tag+'_'+name+'_residual'].mean(1)-pairs[tag+'_observed']
            for q in (.05,.1,.2):
                k=round(q*len(delta));rank=pairs[tag+'_rank'];vel=pairs[tag+'_velocity']
                point=(delta[np.argsort(-rank,kind='stable')[:k]].sum()-delta[np.argsort(-vel,kind='stable')[:k]].sum())/k
                got=primary[tag]['corrections'][name]['policy'][str(q)]
                check(f'private pairs reconstruct {tag}/{name}/{q}',np.isclose(point,got['point'],rtol=1e-9,atol=1e-7))
                check(f'decomposition {tag}/{name}/{q}',np.isclose(sum(got['decomposition'].values()),point,rtol=1e-9,atol=1e-7))
    check('all donor windows retained same populations',all(v['retained_n']==12366 for k,v in r['matching_support'].items() if k!='placebo_sampler'))
    check('three budgets/corrections each seed',all(set(v[t]['corrections'][m]['policy'])=={'0.05','0.1','0.2'} for v in seeds.values() for t in ('treated','placebo') for m in ('log_gbm','linear','poisson')))
    check('support mean-one weights',np.isclose(primary['standardization']['mean_placebo_weight'],1))
    queue=read(OUT/'queue/summary.json');repro=read(OUT/'queue/reproduction.json')
    check('full20legacy+20aligned+6shape summaries',len(queue['cells'])==46)
    check('queue original104545',read(OUT/'queue/population.json')['n_queue_posts']==104545)
    check('queue reports failed archive gate faithfully',queue['promotable']==repro['passed'])
    check('all queue cells three modelseeds',all(c['n_model_seeds']==3 for c in queue['cells']))
    sim=read(OUT/'inference/simulation_summary.json')
    check('all14 simulation cells/2800datasets',len(sim['results'])==14 and sum(c['replicates'] for c in sim['results'])==2800)
    check('simulation source binding',sha(ROOT/'artifact/code/acceptance_inference_v2.py')==sim['binding']['script_sha256'])
    overlap=read(OUT/'overlap/overlap_feasibility.json')
    check('overlap all5folds',len(overlap['fold_progress'])==5 and all(f['status']=='fitted' for f in overlap['fold_progress']))
    check('overlap initiations reconcile',sum(v['initiations'] for v in overlap['by_landmark'].values())==overlap['overall']['initiations'])
    post=OUT/'effects-post/r2'
    check('pre-display diagnostic completed',read(post/'predisplay-status.json')['status']=='complete')
    check('all balancing groups',set(read(OUT/'balance/balance.json')['groups'])=={'treated','placebo'})
    file_manifest=[{'path':str(p.relative_to(ROOT)).replace('\\','/'),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='verification.json' and not p.name.endswith('.tmp')]
    result={'implementation_integrity':'passed','scientific_support':'Separate assessment required; passing checks does not resolve evaluator disagreement, identification, coverage or archive reproduction failures.',
            'checks':checks,'queue_archive_reproduction_passed':repro['passed'],'queue_failed_checks':repro['n_failed'],'aggregate_and_log_manifest':file_manifest}
    target=OUT/'verification.json'
    if target.exists():raise RuntimeError('Refuse to overwrite verification receipt')
    target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'passed_checks':len(checks),'manifest_files':len(file_manifest),'queue_archive_reproduction_passed':repro['passed']}))
if __name__=='__main__':main()
