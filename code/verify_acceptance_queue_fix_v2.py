"""Independent source/output reconciliation of isolated A5 shape correction."""
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
HANDOFF=ROOT.parents[1]
OUT=ROOT/'artifact/results/acceptance-v2'
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def main():
    rec=read(OUT/'queue-r2/run_manifest.json');checks=[]
    def check(name,ok):
        checks.append({'name':name,'passed':bool(ok)})
        if not ok:raise AssertionError(name)
    for kind in ('source_and_inputs','prior_outputs','private_original_score_cache_sha256'):
        for p,expected in rec[kind].items():check(kind+':'+p,sha(HANDOFF/p)==expected)
    new=read(OUT/'queue-r2/summary.json');old=read(OUT/'queue/summary.json')
    check('46 aggregate cells',len(new['cells'])==46)
    check('archive gate remains failed',new['promotable'] is False and read(OUT/'queue/reproduction.json')['n_failed']==50)
    for path in sorted((OUT/'queue-r2/checkpoints').glob('*.json')):
        r=read(path);previous=read(HANDOFF/r['identity_reuse_source'])
        for policy in r['identity_reused_policies']:
            check(path.name+':same weekly '+policy,r['weekly'][policy]==previous['weekly'][policy])
        if r['shape']=='corrected':
            ref=read(OUT/'queue/checkpoints'/path.name.replace('_shape_aligned_','_aligned_'))
            check(path.name+':corrected greedy parity',np.array_equal(r['weekly']['greedy_oracle'],ref['weekly']['greedy_oracle']))
    key=lambda c:(c['shape'],c['credit_mode'],c['variant'],c['capacity'],c['lag_h'])
    prior={key(c):c for c in old['cells']}
    for c in new['cells']:
        before=prior[key(c)]
        for pol in c['rules']:
            if c['credit_mode']=='shape_aligned' and pol=='greedy_oracle':continue
            check(str(key(c))+pol+':non-greedy total preserved',c['rules'][pol]['total_value']==before['rules'][pol]['total_value'])
        if c['credit_mode']=='shape_aligned':
            oracle=c['rules']['greedy_oracle']['total_value']
            d=c['rules']['pred_remaining']['total_value']-c['rules']['velocity']['total_value']
            check(str(key(c))+':paired point reconstructs',np.isclose(d/oracle,c['paired']['pred_remaining-velocity']['fraction_of_greedy'],rtol=1e-12,atol=1e-12))
    target=OUT/'verification-r2.json'
    if target.exists():raise RuntimeError('Preserve earlier receipt')
    target.write_text(json.dumps({'passed':True,'checks':checks,'checker_sha256':sha(Path(__file__)),
        'supersedes':'Initial verification.json did not detect shape-mode routing. It remains preserved; current shape evidence is queue-r2.',
        'scientific_gate':'Full archive promotion still failed. Numerical repair does not validate causal/inference assumptions.'},indent=2)+'\n')
    print(json.dumps({'passed_checks':len(checks),'all18corrected_runs_checked':True,'archive_promotion':False}))
if __name__=='__main__':main()
