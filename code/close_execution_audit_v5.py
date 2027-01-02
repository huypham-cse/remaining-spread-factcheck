"""Final incremental audit: hash every file, reuse proven archive receipts, append coverage."""
import collections,json,re,time
from pathlib import Path
import audit_project_v5 as a
OUT=a.ROOT/'revision-work/EXECUTION-v5-closure'
INITIAL=a.ROOT/'revision-work/EXECUTION-v5'
def main():
    if OUT.exists():raise RuntimeError('Never overwrite a prior audit closure')
    started=time.monotonic();stamp=a.now();files,dirs,errors=a.snapshot()
    olddoc=json.loads((INITIAL/'FILE-INVENTORY.json').read_text(encoding='utf-8'))
    old={f['path']:f for f in olddoc['files']}
    archives0={r['path']:r for r in json.loads((INITIAL/'ARCHIVE-INVENTORY.json').read_text())['archives']}
    schemas0={r['path']:r for r in json.loads((INITIAL/'DATA-SCHEMAS.json').read_text())['files']}
    oldregistry=json.loads((INITIAL/'PARAMETER-REGISTRY.json').read_text(encoding='utf-8'))
    json0={r['path']:r for r in oldregistry['json_document_coverage']}
    del oldregistry
    archives=[];schemas=[];parameters=[];text=[];coverage=[];opaque=[]
    for i,f in enumerate(files):
        p=a.ROOT/f['path'];suffix=p.suffix.lower()
        try:
            if f['entry_type']!='regular_file':
                f['sha256_kind']='reference_not_followed';continue
            f['sha256']=a.sha(p);st=p.stat();f['stable_during_hash']=st.st_size==f['bytes'] and st.st_mtime_ns==f['mtime_ns']
            prior=old.get(f['path']);same=prior is not None and prior.get('sha256')==f['sha256']
            if suffix in {'.zip','.npz','.whl','.tar','.tgz','.gz','.bz2','.xz','.7z'}:
                prior_a=archives0.get(f['path'])
                rec=dict(prior_a) if prior_a and prior_a['sha256']==f['sha256'] else {**a.archive_members(p),'path':f['path'],'sha256':f['sha256']}
                rec['initial_receipt_reused_by_exact_file_sha256']=bool(prior_a and prior_a['sha256']==f['sha256']);archives.append(rec)
            if suffix in {'.npz','.npy','.parquet'}:
                s0=schemas0.get(f['path'])
                schemas.append({**s0,'initial_receipt_reused':True} if s0 and s0['sha256']==f['sha256'] else {'path':f['path'],'sha256':f['sha256'],**a.schemas(p)})
            if suffix=='.py':
                source=p.read_text(encoding='utf-8-sig',errors='replace');rows,errs=a.python_parameters(p,source);parameters.extend(rows);errors.extend(errs)
                coverage.append({'path':f['path'],'sha256':f['sha256'],'coverage':'all Python assignments/defaults/call kwargs parsed again','candidates':len(rows)})
            elif suffix=='.json':
                if '/revision-work/EXECUTION-v5' in '/'+f['path'] and p.name=='RUNTIME-MODELS.json':
                    data=json.loads(p.read_text(encoding='utf-8-sig'));rows,containers=a.json_parameters(p,data);parameters.extend(rows)
                    coverage.append({'path':f['path'],'sha256':f['sha256'],'coverage':'actual saved v5 estimator get_params/fitted iteration report; scalar settings parsed separately from derived audit receipts','candidates':len(rows),'containers':containers})
                elif '/revision-work/EXECUTION-v5' in '/'+f['path']:
                    coverage.append({'path':f['path'],'sha256':f['sha256'],'coverage':'derived audit receipt; hash covered, not recursively reinterpreted as experiment settings'})
                elif same and f['path'] in json0:
                    coverage.append({**json0[f['path']],'coverage':'unchanged JSON coverage inherited from initial parameter registry by exact SHA256'})
                else:
                    data=json.loads(p.read_text(encoding='utf-8-sig',errors='replace'))
                    if '/data/raw/' in f['path']:
                        coverage.append({'path':f['path'],'sha256':f['sha256'],'coverage':'raw records; values are data, not runtime parameters','top_type':type(data).__name__});continue
                    rows,containers=a.json_parameters(p,data);parameters.extend(rows)
                    coverage.append({'path':f['path'],'sha256':f['sha256'],'coverage':'new/changed JSON scalars and container metadata parsed','candidates':len(rows),'containers':containers})
            elif suffix in {'.md','.tex','.bib','.sh','.ini','.cfg','.toml','.yaml','.yml','.cls','.sty','.bst'} or p.name.lower().startswith('requirements') or (suffix in {'.txt','.log','.jsonl'} and '/data/' not in f['path']):
                source=p.read_text(encoding='utf-8-sig',errors='replace')
                for ln,line in enumerate(source.splitlines(),1):
                    layout=suffix in {'.cls','.sty','.bst'} and (re.search(r'\d',line) or re.search(r'\\(?:def|newcommand|renewcommand|setlength|newlength|setcounter|newcounter|providecommand|DeclareOption)\b',line))
                    if layout or (re.search(r'\d',line) and (a.META_RX.search(line) or '=' in line or '\\newcommand' in line)) or p.name.lower().startswith('requirements'):
                        text.append({'source':f['path'],'line':ln,'expression':line,'classification':'TeX layout/template candidate' if layout else 'document/config/log candidate','resolution':'documented candidate, not proof of runtime use'})
                coverage.append({'path':f['path'],'sha256':f['sha256'],'coverage':'complete text read and parameter candidates extracted'})
            elif suffix in {'.pkl','.pickle','.joblib'}:
                opaque.append({'path':f['path'],'sha256':f['sha256'],'coverage':'serialized fitted state hashed; actual fit settings require job binding/get_params; not executed by inventory'})
            else:
                coverage.append({'path':f['path'],'sha256':f['sha256'],'coverage':
                    'raw text/data records hashed as data, not reinterpreted as hyperparameters' if suffix=='.txt' and '/data/' in f['path'] else
                    'derived TeX bibliography/auxiliary state hashed; source/build manifest authoritative' if suffix in {'.bbl','.aux','.out','.blg'} else
                    'binary or other non-parameter file hashed; data schemas/archive receipts/render checks apply where separately recorded'})
        except Exception as e:errors.append({'path':f['path'],'error':repr(e)})
        if (i+1)%500==0:print('HASHED',i+1,len(files),flush=True)
    a.ID_RX=re.compile(r'(?<![A-Za-z0-9_])(?:[ABE]\d{1,2}|R\d{1,2}(?:\.\d{1,2})?[a-z]?|[NPIQ]\d{2}|P[012])(?![A-Za-z0-9_])')
    documents,reqs,normative=a.markdown_audit(files);preserve=a.preservation(files)
    current={f['path']:f for f in files}
    added=[f for f in files if f['path'] not in old]
    changed=[{'before':old[p],'after':f} for p,f in current.items() if p in old and old[p].get('sha256')!=f.get('sha256')]
    deleted=[p for p in old if p not in current]
    OUT.mkdir(parents=True)
    a.write_json(OUT/'FILE-INVENTORY.json',{'snapshot_utc':stamp,'files':files,'directories':dirs,'errors':errors,'scope':'all workspace files before closure outputs; closure outputs in OUTPUT-MANIFEST, no recursive self-hash'})
    a.write_json(OUT/'DELTA-INVENTORY.json',{'initial_snapshot':olddoc['snapshot_utc'],'new':added,'changed':changed,'deleted':deleted})
    a.write_json(OUT/'ARCHIVE-INVENTORY.json',{'archives':archives,'nested_policy':'nested archives remain hashed opaque members; partial external prefix is not a complete archive'})
    a.write_json(OUT/'DATA-SCHEMAS.json',{'files':schemas})
    a.write_json(OUT/'PARAMETER-REGISTRY-ADDENDUM.json',{'initial_registry':a.rel(INITIAL/'PARAMETER-REGISTRY.json'),'initial_registry_sha256':a.sha(INITIAL/'PARAMETER-REGISTRY.json'),
        'scope':'all Python/text candidates reread, new/changed JSON parsed; unchanged JSON inherited by hash, audit outputs explicitly classified','candidates':parameters,'text_candidates':text,'file_coverage':coverage,'opaque_fitted_states':opaque,
        'unresolved':'Dynamic expressions are retained, not silently evaluated. Static candidates and stored scalars do not prove effective runtime settings; named per-job manifests remain authoritative.'})
    a.write_json(OUT/'MD-READ-RECEIPT.json',{'documents':documents,'all_requirement_occurrences':reqs,'all_normative_lines':normative,'candidate_id_warning':'lexical occurrence is not necessarily a task; use current tracker and precedence addendum'})
    a.write_json(OUT/'PRESERVATION.json',preserve)
    end,_,enderr=a.snapshot();endmap={f['path']:f for f in end};own=a.rel(OUT)+'/'
    late=[p for p in endmap if not p.startswith(own) and (p not in current or endmap[p]['bytes']!=current[p]['bytes'] or endmap[p]['mtime_ns']!=current[p]['mtime_ns'])]
    deleted_during=[p for p in current if p not in endmap]
    initial_preserve=json.loads((INITIAL/'PRESERVATION.json').read_text())
    expected_deltas={x['path']:x['current_sha256'] for x in initial_preserve['baseline_checks'] if x['status']!='match'}
    actual_deltas={x['path']:x['current_sha256'] for x in preserve['baseline_checks'] if x['status']!='match'}
    summary={'snapshot_utc':stamp,'client_date':'2026-11-07 Asia/Saigon','files':len(files),'total_bytes':sum(f['bytes'] for f in files),'new_since_initial':len(added),'changed_since_initial':len(changed),'deleted_since_initial':deleted,
        'archives':len(archives),'archive_members':sum(len(x.get('members',[])) for x in archives),'schemas':len(schemas),'markdown_files_read':len(documents),'markdown_characters_read':sum(x['character_count'] for x in documents),
        'parameter_candidates_added_or_reread':len(parameters),'dynamic_candidates_added_or_reread':sum(x.get('resolution')=='dynamic_or_requires_symbol_environment' for x in parameters),
        'baseline_counts':preserve['baseline_counts'],'restored_all_match':preserve['restored_all_match'],'errors':errors,'unstable_files':[x['path'] for x in files if x.get('stable_during_hash') is False],
        'concurrent_nonclosure_changes':late,'deleted_during_closure':deleted_during,'end_scan_errors':enderr,'wall_seconds':time.monotonic()-started,
        'original_deltas_exactly_match_initial':actual_deltas==expected_deltas,
        'not_a_claim_every_binary_semantically_read_or_all_runtime_expressions_resolved':True}
    summary['inventory_closure_pass']=not(errors or enderr or late or deleted_during or deleted or summary['unstable_files']) and preserve['restored_all_match'] and actual_deltas==expected_deltas
    a.write_json(OUT/'SUMMARY.json',summary)
    a.write_json(OUT/'OUTPUT-MANIFEST.json',{'files':{p.name:{'sha256':a.sha(p),'bytes':p.stat().st_size} for p in OUT.iterdir() if p.is_file()},'source_sha256':a.sha(Path(__file__)),'self_hash_excluded':True})
    print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
