"""Build and verify an aggregate-only revision ZIP from an explicit allowlist."""
import argparse, hashlib, json, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CODE=['core.py','config.json','x_experiment.py','x_queue.py','x_effects.py','prep_x.py','download_data.py',
      'revision_analysis.py','make_revision_assets.py','build_revision_package.py','test_revision.py']
RESULTS=['x_effects.json','x_queue.json','revision_effects.json','revision_rolling.json','revision_optimal.json']
DOCS=['README.md','REVISION-README.md','DATA.md','PROOFS.md']
GENERATED=['revision_bias.tex','revision_match.tex','revision_balance.tex','revision_heterogeneity.tex','revision_dr.tex',
           'revision_forecast.tex','revision_monthly_queue.tex','revision_optimal.tex','revision_summary.tex','revision_numbers.tex']
ALLOW=(['artifact/code/'+x for x in CODE]+['artifact/results/'+x for x in RESULTS]+['artifact/'+x for x in DOCS]+
       ['manuscript/generated/'+x for x in GENERATED]+['manuscript/supplement.tex','manuscript/supplement.pdf','manuscript/references.bib'])
FORBIDDEN_KEYS={'ids','tweet_id','tweet_ids','post_id','post_ids','user_id','user_ids','note_id','note_ids','rows','counts','cf_cum','k_display','matches','per_post','records'}
def audit_json(value,path='$'):
    if isinstance(value,dict):
        for key,item in value.items():
            if key.lower() in FORBIDDEN_KEYS:raise ValueError('Record-like key: '+path+'.'+key)
            audit_json(item,path+'.'+key)
    elif isinstance(value,list):
        if len(value)>250:raise ValueError('Unreviewed long array: '+path)
        for i,item in enumerate(value):audit_json(item,path+f'[{i}]')
    elif isinstance(value,str):
        if '/Users/' in value or 'sk-proj-' in value:raise ValueError('Private path or credential-like string')

def verify(path):
    with zipfile.ZipFile(path) as z:
        names=z.namelist();assert len(names)==len(set(names)),'Duplicate ZIP members'
        man=json.loads(z.read('MANIFEST.json'));expected={x['path'] for x in man['files']}
        assert expected==set(ALLOW),'Manifest differs from reviewed allowlist'
        assert set(names)==expected|{'MANIFEST.json'},'Extra/missing package members'
        for item in man['files']:
            name=item['path'];data=z.read(name)
            assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256'],name
            assert not any(x in Path(name).parts for x in ['data','.venv','__pycache__','.git'])
            assert Path(name).suffix not in ['.npz','.parquet','.csv','.tsv','.pkl','.log']
            if name.startswith('artifact/results/') and name.endswith('.json'):audit_json(json.loads(data))
    return len(expected)

def build():
    release=ROOT/'releases';release.mkdir(exist_ok=True);dest=release/'counteract-aggregate-supplement-20261008.zip'
    files=[];contents={}
    for name in ALLOW:
        path=ROOT/name
        if path.is_symlink():raise ValueError('Symlink rejected: '+name)
        data=path.read_bytes()
        if name.startswith('artifact/results/') and name.endswith('.json'):audit_json(json.loads(data))
        contents[name]=data;files.append({'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    manifest={'schema_version':1,'boundary':'Code, aggregate results, aggregate-only supplement. The separate main manuscript and its illustrative post are not packaged.',
      'excluded':['raw files','per-post data and identifiers','processed arrays','matched donor indices','counterfactual trajectories','model caches','logs','credentials','virtual environments','main manuscript individual example'],
      'verification':'Exact allowlist/member equality; per-file SHA-256 and size; aggregate JSON key/array audit. These checks support a content-reviewed allowlist and are not a universal privacy theorem.',
      'files':files}
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name,data in sorted(contents.items()):z.writestr(name,data)
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
    n=verify(dest)
    (release/'counteract-aggregate-supplement-20261008.MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    digest=hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix('.zip.sha256').write_text(digest+'  '+dest.name+'\n')
    print(json.dumps({'zip':str(dest),'payload_files':n,'sha256':digest,'verified':True}))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--verify',type=Path);args=parser.parse_args()
    if args.verify:print('Verified',verify(args.verify),'payload files')
    else:build()
