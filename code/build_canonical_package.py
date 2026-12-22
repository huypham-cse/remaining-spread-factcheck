"""Build/verify the explicit aggregate-only canonical paper release."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from build_revision_package import audit_json

ROOT=Path(__file__).resolve().parents[2]
CODE=['core.py','config.json','download_data.py','prep_x.py','prep_twitter.py','prep_weibo.py','cn_delays.py',
      'descriptives.py','x_experiment.py','x_effects.py','x_queue.py','x_queue_cn.py','semi_synth.py',
      'simulate_families.py','theory_check.py','paperfig.py','show.py','make_paper_assets.py',
      'revision_analysis.py','revision2_extra.py','make_revision_assets.py','build_revision_package.py',
      'test_revision.py','revision_joint.py','test_joint_diagnostics.py','canonical_config.json',
      'requirements-revision.txt','make_canonical_assets.py','verify_canonical.py','build_revision_documents.py','build_canonical_package.py']
RESULTS=['cn_delays.json','descriptives.json','prep_x_stats.json','prep_twitter_stats.json','prep_weibo_stats.json',
         'x_effects.json','x_queue.json','revision_effects.json','revision_rolling.json','revision_optimal.json',
         'x_main.json','x_iid.json','x_fixed.json','x_scaled.json','x_matched_all.json','x_h24.json',
         'semi_twitter_main.json','semi_weibo_main.json','sim_families.json','theory_check.json']
ARCHIVED=['x_effects.json','x_effects_splits.json','x_queue.json','x_queue_raw.json','revision2_extra.json']
NEW=['joint_diagnostics.json','reproduction.json']
SECTIONS=['01-introduction.tex','03-theory.tex','04-setup.tex','05-results.tex','06-ethics.tex','07-conclusion.tex']
GENERATED=['numbers.tex','revision_balance.tex','revision_bias.tex','revision_dr.tex','revision_forecast.tex',
           'revision_heterogeneity.tex','revision_match.tex','revision_monthly_queue.tex','revision_numbers.tex',
           'revision_optimal.tex','revision_summary.tex']
CANONICAL=['numbers.tex','joint_numbers.tex','tab_effects.tex','tab_queue.tex','tab_joint.tex','tab_queue_paired.tex',
           'fig_main.pdf','fig_main.png','fig1_overview.pdf','fig1_overview.png','revision_monthly_queue.tex','asset_provenance.json']
ALLOW=(['README.md']+['artifact/code/'+n for n in CODE]+['artifact/results/'+n for n in RESULTS]+
       ['artifact/results/rerun-20261011/'+n for n in ARCHIVED]+['artifact/results/revision-20261105/'+n for n in NEW]+
       ['artifact/'+n for n in ['README.md','DATA.md','PROOFS.md','REVISION-README.md','REVISION-20261105.md']]+
       ['artifact/docs/ANALYSIS-PROTOCOL.md']+['manuscript/'+n for n in ['main.tex','main.pdf','supplement.tex','supplement.pdf','references.bib']]+
       ['manuscript/sections/'+n for n in SECTIONS]+['manuscript/generated/'+n for n in GENERATED]+
       ['manuscript/generated/canonical/'+n for n in CANONICAL])


def verify(path):
    with zipfile.ZipFile(path) as z:
        names=z.namelist();assert len(names)==len(set(names)),'Duplicate members'
        m=json.loads(z.read('MANIFEST.json'));expected={x['path'] for x in m['files']}
        assert expected==set(ALLOW),'Manifest does not match explicit allowlist'
        assert set(names)==expected|{'MANIFEST.json'},'Extra/missing member'
        for item in m['files']:
            name=item['path'];data=z.read(name)
            assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256'],name
            assert not any(part in ['data','work','__pycache__','.venv','.git'] for part in Path(name).parts),name
            assert Path(name).suffix not in ['.npz','.parquet','.csv','.tsv','.pkl','.log'],name
            if name.startswith('artifact/results/') and name.endswith('.json'):audit_json(json.loads(data))
    return len(expected)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify',type=Path);args=parser.parse_args()
    if args.verify:
        print('Verified',verify(args.verify),'explicit payload files');return
    release=ROOT/'releases';release.mkdir(exist_ok=True)
    target=release/'counteract-canonical-20261105.zip';files=[];contents={}
    for name in ALLOW:
        path=ROOT/name
        if path.is_symlink():raise ValueError('Symlink rejected: '+name)
        data=path.read_bytes()
        if name.startswith('artifact/results/') and name.endswith('.json'):audit_json(json.loads(data))
        contents[name]=data;files.append({'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    manifest={'schema_version':1,'run_id':'revision-20261105',
              'scope':'Code, aggregate results, revised paper/supplement, numerical schematic. Local per-post caches and acquired data excluded.',
              'reproduction':'Aggregate regeneration is self-contained. Model refitting requires separately acquired inputs under their terms; legacy scripts are retained as provenance and are not the canonical entry point.',
              'files':files}
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in sorted(contents.items()):
            info=zipfile.ZipInfo(name,date_time=(2026,11,5,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,data)
        info=zipfile.ZipInfo('MANIFEST.json',date_time=(2026,11,5,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(info,json.dumps(manifest,indent=2)+'\n')
    count=verify(target);digest=hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix('.zip.sha256').write_text(digest+'  '+target.name+'\n',encoding='utf-8')
    target.with_suffix('.MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'archive':str(target),'payload_files':count,'sha256':digest,'verified':True}))


if __name__=='__main__':main()
