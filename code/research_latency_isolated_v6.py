"""Bounded saved-model workload replay after scientific fits stop; no refits/schedules."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json,pickle,time,subprocess,gc
from pathlib import Path
import numpy as np,joblib
from threadpoolctl import threadpool_info,threadpool_limits
import research_queue_features_v6 as f
LIMIT=threadpool_limits(1)
OUT=f.ART/'results/research-v6/latency-isolated.json'
def main():
    if OUT.exists():raise RuntimeError('Preserve previous profile')
    files=[Path(__file__),Path(f.__file__),f.SPACE/'revision-work/EXECUTION-v6/EXECUTION-RESUME.md',f.PROTOCOL,Path(f.q.PROC)/'x_panel.npz',f.ART/'results/rerun-20261011/x_noted_cf_rerun.npz']
    for s in f.q.legacy.SEEDS:files.extend([f.WORK/f'model-seed-{s}.pkl',f.q.WORK/f'models_seed{s}.joblib',f.q.WORK/f'scores_seed{s}_corrected.npz'])
    binding={str(p):f.sha(p) for p in files}
    check=subprocess.run(['powershell','-NoProfile','-Command',"Get-CimInstance Win32_Process -Filter \"name = 'python.exe'\" | Select-Object ProcessId,CommandLine | ConvertTo-Json"],capture_output=True,text=True,check=True).stdout
    active=json.loads(check) if check.strip() else [];active=[active] if isinstance(active,dict) else active
    forbidden=('research_cross_source_v6.py','research_queue_features_v6.py --run')
    if any(any(x in (r.get('CommandLine') or '') for x in forbidden) for r in active):raise RuntimeError('Scientific fit/schedule job still active')
    started=time.monotonic();pop=f.stress.load_population();cum=pop['cum'];fol=pop['fol'];z=np.load(Path(f.q.PROC)/'x_panel.npz');ver=z['verified'].astype(float)[pop['rows']];z.close();records=[]
    for seed in f.q.legacy.SEEDS:
        model=pickle.loads((f.WORK/f'model-seed-{seed}.pkl').read_bytes());full=joblib.load(f.q.WORK/f'models_seed{seed}.joblib')['models']['R']
        with np.load(f.q.WORK/f'scores_seed{seed}_corrected.npz') as cache:pR=cache['pR']
        records.extend(f.timing(cum,fol,ver,model,full,pR,seed));del model,full,pR;gc.collect()
    full=[r for r in records if r['model']=='full11'];small=[r for r in records if r['model']=='age_velocity']
    ratios=[{'seed':a['seed'],'bin':a['bin'],'feature_time_ratio_small_over_full':b['median_features_seconds']/a['median_features_seconds'],
       'prediction_time_ratio_small_over_full':b['median_predict_seconds']/a['median_predict_seconds'],
       'input_matrix_bytes_ratio':b['input_matrix_bytes']/a['input_matrix_bytes']} for a,b in zip(full,small)]
    value={'bound_inputs':binding,'source_inputs_unchanged':all(f.sha(Path(p))==h for p,h in binding.items()),'records':records,'matched_ratios':ratios,
       'n_fixed_posts':10000,'bins':f.TIMING_BINS,'warmups':1,'recorded_repeats':3,'threads':threadpool_info(),'process_inventory_before':active,
       'wall_seconds':time.monotonic()-started,'new_fits':0,'new_schedules':0,
       'scope':'No local scientific fit/schedule jobs active. Shared desktop workload, not hardware/system isolation. All3seeds×5bins/repeats retained; tree counts and early stopping differ. Input matrix bytes are not persistent state; no deployment cost guarantee.'}
    f.save(OUT,value);print('ISOLATED PROFILE COMPLETE',len(records),round(value['wall_seconds'],2),flush=True)
if __name__=='__main__':main()
