"""Read only models created in this reviewed v5 run; recover actual estimator defaults."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import json,pickle,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HANDOFF=ROOT.parents[1]
OUT=HANDOFF/'revision-work/EXECUTION-v5/RUNTIME-MODELS.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def safe(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,(str,int,float,bool)) or x is None:return x
    if isinstance(x,(tuple,list)):return [safe(y) for y in x]
    if isinstance(x,dict):return {str(k):safe(v) for k,v in x.items()}
    return repr(x)
def main():
    if OUT.exists():raise RuntimeError('Preserve prior runtime audit')
    paths=sorted((ROOT/'artifact/work/research-v5/forecasts').glob('models-*.pkl'))+sorted((ROOT/'artifact/work/research-v5/recovery').glob('*/models.pkl'))
    records=[]
    for p in paths:
        before=sha(p);obj=pickle.loads(p.read_bytes());models=[];scalars=[];visited={}
        def walk(x,key):
            if hasattr(x,'get_params'):
                if id(x) in visited:models.append({'key':key,'same_fitted_object_as':visited[id(x)]});return
                visited[id(x)]=key
                rec={'key':key,'class':type(x).__module__+'.'+type(x).__name__,'params':safe(x.get_params(deep=False))}
                for name in ('n_iter_','n_features_in_','do_early_stopping_'):
                    if hasattr(x,name):rec[name]=safe(getattr(x,name))
                models.append(rec)
            elif isinstance(x,dict):
                for k,v in x.items():walk(v,key+'/'+str(k))
            elif isinstance(x,(list,tuple)):
                for j,v in enumerate(x):walk(v,key+'/'+str(j))
            elif isinstance(x,(str,int,float,bool,np.generic)) or x is None:scalars.append({'key':key,'value':safe(x)})
        walk(obj,'');assert before==sha(p)
        records.append({'path':str(p.relative_to(ROOT)),'sha256':before,'unique_fitted_models':len(visited),'models':models,'bundle_scalar_settings':scalars})
    report={'scope':'actual v5 saved estimator get_params and fitted stopping counts; checkpoint bytes unchanged; no new fits','checkpoints':records,
       'checkpoint_count':len(records),'unique_model_objects_across_checkpoints':sum(r['unique_fitted_models'] for r in records),
       'not_included':'Original/old-v2 fitted states stay governed by their named manifests and forecast independent verification. Riskset models were not saved; source, prefIt manifest, fold prediction receipts and fitted iteration metadata are the evidence, not a claimed deserialization audit.'}
    OUT.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8');print('RUNTIME',report['checkpoint_count'],report['unique_model_objects_across_checkpoints'])
if __name__=='__main__':main()
