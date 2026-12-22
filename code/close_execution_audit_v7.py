"""Read-only v7 closure; new receipts only, no model execution or old-ledger writes.

Run only after every scientific/document worker has stopped writing. Reuse prior
archive/schema/JSON coverage solely when the entire file SHA256 still matches.
"""
import argparse,collections,hashlib,json,re,time
from pathlib import Path
import audit_project_v5 as a

INITIAL=a.ROOT/'revision-work/EXECUTION-v5'
PREVIOUS=a.ROOT/'revision-work/EXECUTION-v6-closure'
DEFAULT_OUT=a.ROOT/'revision-work/EXECUTION-v7-closure'
AUDIT_JSON_NAMES={'FILE-INVENTORY.json','ARCHIVE-INVENTORY.json','DATA-SCHEMAS.json',
    'PARAMETER-REGISTRY.json','PARAMETER-REGISTRY-ADDENDUM.json','MD-READ-RECEIPT.json',
    'PRESERVATION.json','AUDIT-SUMMARY.json','SUMMARY.json','OUTPUT-MANIFEST.json','DELTA-INVENTORY.json'}
TEXT_SUFFIXES={'.md','.tex','.bib','.sh','.ini','.cfg','.toml','.yaml','.yml','.cls','.sty','.bst'}
ARCHIVE_SUFFIXES={'.zip','.npz','.whl','.tar','.tgz','.gz','.bz2','.xz','.7z'}
RUNTIME_NAME_RX=re.compile(r'prefit|pre-fit|fitted|fold|runtime|model|training|binding|manifest',re.I)

def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def provenance(path):return {'path':a.rel(path),'sha256':a.sha(path)}
def exact_metadata(record):
    return tuple(record.get(k) for k in ('entry_type','bytes','mtime_ns','link_target'))
def derived_audit_json(path):
    """Exact known receipt names in audit dirs; do not blanket-skip v7 runtime JSON."""
    rp=a.rel(path)
    return path.name in AUDIT_JSON_NAMES and rp.startswith('revision-work/EXECUTION-v')
def historical_indices():
    """Latest receipt wins an index slot; actual reuse still requires exact hash."""
    archives={};schemas={};json_coverage={};sources=[]
    for directory in (INITIAL,PREVIOUS):
        for name,target,key in [('ARCHIVE-INVENTORY.json',archives,'archives'),('DATA-SCHEMAS.json',schemas,'files')]:
            path=directory/name;doc=load(path);sources.append(provenance(path))
            for item in doc[key]:target[item['path']]=dict(item,coverage_receipt=a.rel(path))
    path=INITIAL/'PARAMETER-REGISTRY.json';doc=load(path);sources.append(provenance(path))
    for item in doc['json_document_coverage']:json_coverage[item['path']]=dict(item,coverage_receipt=a.rel(path))
    del doc
    path=PREVIOUS/'PARAMETER-REGISTRY-ADDENDUM.json';doc=load(path);sources.append(provenance(path))
    for item in doc['file_coverage']:
        if Path(item['path']).suffix.lower()=='.json' and item.get('sha256'):
            json_coverage[item['path']]=dict(item,coverage_receipt=a.rel(path))
    return archives,schemas,json_coverage,sources

def text_parameters(path,source):
    rows=[];suffix=path.suffix.lower()
    for line_no,line in enumerate(source.splitlines(),1):
        layout=suffix in {'.cls','.sty','.bst'} and (re.search(r'\d',line) or re.search(r'\\(?:def|newcommand|renewcommand|setlength|newlength|setcounter|newcounter|providecommand|DeclareOption)\b',line))
        if layout or (re.search(r'\d',line) and (a.META_RX.search(line) or '=' in line or '\\newcommand' in line)) or path.name.lower().startswith('requirements'):
            rows.append({'source':a.rel(path),'line':line_no,'expression':line,
                'classification':'TeX layout/template candidate' if layout else 'document/config/log candidate',
                'resolution':'documented candidate, not proof of effective runtime use'})
    return rows

def scan_file(record,archives0,schemas0,json0,archives,schemas,parameters,text,coverage,opaque,errors):
    path=a.ROOT/record['path'];suffix=path.suffix.lower()
    if record['entry_type']!='regular_file':
        record['sha256_kind']='link_target_text_not_target_bytes'
        record['sha256']=hashlib.sha256(record.get('link_target','').encode()).hexdigest()
        coverage.append({'path':record['path'],'sha256':record['sha256'],'coverage':'link/reparse reference inventoried; external target not followed'})
        return
    record['sha256']=a.sha(path);st=path.stat()
    record['stable_during_hash']=st.st_size==record['bytes'] and st.st_mtime_ns==record['mtime_ns']
    if suffix in ARCHIVE_SUFFIXES:
        prior=archives0.get(record['path']);reuse=prior is not None and prior['sha256']==record['sha256']
        entry=dict(prior) if reuse else {**a.archive_members(path),'path':record['path'],'sha256':record['sha256']}
        entry['previous_member_receipt_reused_by_exact_file_sha256']=reuse;archives.append(entry)
    if suffix in {'.npz','.npy','.parquet'}:
        prior=schemas0.get(record['path']);reuse=prior is not None and prior['sha256']==record['sha256']
        schemas.append({**prior,'previous_schema_reused_by_exact_file_sha256':True} if reuse else {'path':record['path'],'sha256':record['sha256'],**a.schemas(path)})
    common={'path':record['path'],'sha256':record['sha256']}
    if suffix=='.py':
        source=path.read_text(encoding='utf-8-sig',errors='replace');rows,errs=a.python_parameters(path,source)
        parameters.extend(rows);errors.extend(errs)
        coverage.append({**common,'coverage':'all Python assignments/defaults/call kwargs parsed again','candidates':len(rows)})
    elif suffix=='.json':
        if derived_audit_json(path):
            coverage.append({**common,'coverage':'derived audit receipt hashed; its registry/full-text entries are not recursively interpreted as experiment settings'})
        elif '/data/raw/' in record['path']:
            coverage.append({**common,'coverage':'raw JSON data records hashed, not reinterpreted as runtime parameters'})
        elif record['path'] in json0 and json0[record['path']].get('sha256')==record['sha256']:
            coverage.append({**json0[record['path']],**common,'coverage':'unchanged JSON candidate/container coverage inherited by exact SHA256; original resolution limits retained'})
        else:
            data=load(path);rows,containers=a.json_parameters(path,data);parameters.extend(rows)
            runtime=bool(RUNTIME_NAME_RX.search(path.name))
            coverage.append({**common,'coverage':'new/changed runtime/config/fit/fold manifest scalars parsed' if runtime else 'new/changed JSON metadata scalars/container summaries parsed',
                'candidates':len(rows),'containers':containers,
                'runtime_warning':'stored values support their named source/run; static extraction is not a new fitting or execution audit'})
    elif suffix in TEXT_SUFFIXES or path.name.lower().startswith('requirements') or (suffix in {'.txt','.log','.jsonl'} and '/data/' not in record['path']):
        source=path.read_text(encoding='utf-8-sig',errors='replace');rows=text_parameters(path,source);text.extend(rows)
        coverage.append({**common,'coverage':'complete text read; numerical/document/template parameter candidates extracted','candidates':len(rows)})
    elif suffix in {'.pkl','.pickle','.joblib'}:
        opaque.append({**common,'coverage':'serialized fitted state hashed, not deserialized/executed by closure; named runtime/get_params/fitted-fold/verification reports supply setting evidence'})
    else:
        category=('raw text data records hashed as data, not hyperparameters' if suffix=='.txt' and '/data/' in record['path'] else
             'derived TeX bibliography/auxiliary state hashed; source/build manifest authoritative' if suffix in {'.bbl','.aux','.out','.blg'} else
             'incomplete external transport/member hashed, not treated as valid complete archive/Parquet' if suffix=='.incomplete' or 'prefix-incomplete' in path.name else
             'binary/other non-parameter file hashed; archive/schema/PDF render checks apply through separate receipts')
        coverage.append({**common,'coverage':category})

def compare_snapshots(start,end,own_prefix):
    """Ordinary adds/changes/deletions are all explicit, including vanished start keys."""
    left={x['path']:x for x in start};right={x['path']:x for x in end}
    added=[p for p in right if not p.startswith(own_prefix) and p not in left]
    deleted=[p for p in left if p not in right]
    changed=[p for p in left if p in right and exact_metadata(left[p])!=exact_metadata(right[p])]
    return {'added_during_closure':added,'changed_during_closure':changed,'deleted_during_closure':deleted}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=DEFAULT_OUT);args=parser.parse_args()
    out=args.output.resolve()
    if not out.is_relative_to(a.ROOT):raise ValueError('Closure must stay in intended workspace')
    if out.exists():raise RuntimeError('Never overwrite completed/interrupted closure; select a fresh version')
    started=time.monotonic();stamp=a.now();files,dirs,errors=a.snapshot()
    previous_inventory=load(PREVIOUS/'FILE-INVENTORY.json');old={x['path']:x for x in previous_inventory['files']}
    archives0,schemas0,json0,receipt_sources=historical_indices()
    archives=[];schemas=[];parameters=[];text=[];coverage=[];opaque=[]
    for i,record in enumerate(files):
        try:scan_file(record,archives0,schemas0,json0,archives,schemas,parameters,text,coverage,opaque,errors)
        except Exception as exc:errors.append({'path':record['path'],'phase':'hash/schema/archive/parameter','error':repr(exc)})
        if (i+1)%500==0:print('HASHED',i+1,len(files),flush=True)
    # Existing helper is read-only; this process-local regex extends IDs to current F phases and v7 editorial tasks.
    a.ID_RX=re.compile(r'(?<![A-Za-z0-9_])(?:[ABEF]\d{1,2}|R\d{1,2}(?:\.\d{1,2})?[a-z]?|[NPIQ]\d{2}|P[012])(?![A-Za-z0-9_])')
    documents,reqs,normative=a.markdown_audit(files);preserve=a.preservation(files)
    current={x['path']:x for x in files}
    added=[x for x in files if x['path'] not in old]
    changed=[{'before':old[p],'after':x} for p,x in current.items() if p in old and old[p].get('sha256')!=x.get('sha256')]
    deleted=[p for p in old if p not in current]
    out.mkdir(parents=True)
    a.write_json(out/'FILE-INVENTORY.json',{'snapshot_utc':stamp,'files':files,'directories':dirs,'errors':errors,
        'scope':'all workspace files before new closure receipts; own output hashes in OUTPUT-MANIFEST; no recursive self-hash'})
    a.write_json(out/'DELTA-INVENTORY.json',{'previous_snapshot':previous_inventory['snapshot_utc'],'previous_inventory':provenance(PREVIOUS/'FILE-INVENTORY.json'),
        'new':added,'changed':changed,'deleted':deleted})
    a.write_json(out/'ARCHIVE-INVENTORY.json',{'archives':archives,'receipt_sources':receipt_sources,
        'nested_policy':'nested archives remain hashed opaque members; no extraction/recursive expansion; incomplete external transport not a complete archive'})
    a.write_json(out/'DATA-SCHEMAS.json',{'files':schemas,'scope':'NPY/NPZ headers and complete Parquet footers; not all raw record semantics'})
    a.write_json(out/'PARAMETER-REGISTRY-ADDENDUM.json',{'inherited_registry_receipts':receipt_sources,
        'scope':'all Python/text/layout candidates reread; new/changed JSON runtime/fit/fold/default/config scalars parsed, unchanged JSON inherited only by exact file SHA256',
        'candidates':parameters,'text_candidates':text,'file_coverage':coverage,'opaque_fitted_states':opaque,
        'unresolved':'Dynamic/data/import/environment-dependent expressions remain unresolved. Stored scalars/static candidates are not proof of effective runtime values. Named fit/prefit/fold/model/runtime/verification receipts remain authoritative; no model execution occurs here.'})
    a.write_json(out/'MD-READ-RECEIPT.json',{'documents':documents,'all_requirement_occurrences':reqs,'all_normative_lines':normative,
        'candidate_id_warning':'lexical occurrence is not necessarily a task; F0-F6, v7 editorial tasks and prior IDs require current tracker/precedence context, not automatic command activation'})
    a.write_json(out/'PRESERVATION.json',preserve)
    end,enddirs,end_errors=a.snapshot();delta=compare_snapshots(files,end,a.rel(out)+'/')
    startdirs={x['path'] for x in dirs};finishdirs={x['path'] for x in enddirs};own=a.rel(out)
    added_dirs=sorted(p for p in finishdirs-startdirs if p!=own and not p.startswith(own+'/'))
    deleted_dirs=sorted(startdirs-finishdirs)
    baseline=load(INITIAL/'PRESERVATION.json')
    expected={x['path']:x['current_sha256'] for x in baseline['baseline_checks'] if x['status']!='match'}
    actual={x['path']:x['current_sha256'] for x in preserve['baseline_checks'] if x['status']!='match'}
    unstable=[x['path'] for x in files if x.get('stable_during_hash') is False]
    summary={'snapshot_utc':stamp,'client_date':'2026-11-07 Asia/Saigon','files':len(files),'directories':len(dirs),'total_bytes':sum(x['bytes'] for x in files),
        'new_since_previous_closure':len(added),'changed_since_previous_closure':len(changed),'deleted_since_previous_closure':deleted,
        'archives':len(archives),'archive_members':sum(len(x.get('members',[])) for x in archives),
        'reused_archive_receipts':sum(x.get('previous_member_receipt_reused_by_exact_file_sha256',False) for x in archives),
        'schemas':len(schemas),'markdown_files_read':len(documents),'markdown_characters_read':sum(x['character_count'] for x in documents),
        'parameter_candidates_added_or_reread':len(parameters),'text_parameter_candidates':len(text),
        'dynamic_candidates_added_or_reread':sum(x.get('resolution')=='dynamic_or_requires_symbol_environment' for x in parameters),
        'json_files_coverage_records':sum(Path(x['path']).suffix.lower()=='.json' for x in coverage),
        'baseline_counts':preserve['baseline_counts'],'restored_all_match':preserve['restored_all_match'],'original_deltas_exactly_match_initial':actual==expected,
        'errors':errors,'unstable_files':unstable,**delta,'added_directories_during_closure':added_dirs,'deleted_directories_during_closure':deleted_dirs,
        'end_scan_errors':end_errors,'wall_seconds':time.monotonic()-started,
        'not_a_claim_every_binary_semantically_read_or_all_runtime_expressions_resolved':True,
        'concurrency_limit':'Start/end metadata and post-hash stat checks detect ordinary changes; this is not an adversarial filesystem snapshot/locking primitive.'}
    summary['inventory_closure_pass']=not(errors or end_errors or unstable or deleted or added_dirs or deleted_dirs or any(delta.values())) and preserve['restored_all_match'] and actual==expected
    a.write_json(out/'SUMMARY.json',summary)
    a.write_json(out/'OUTPUT-MANIFEST.json',{'files':{p.name:{'sha256':a.sha(p),'bytes':p.stat().st_size} for p in out.iterdir() if p.is_file()},
        'source_sha256':a.sha(Path(__file__)),'helper_sha256':a.sha(Path(a.__file__)),'self_hash_excluded':True,
        'snapshot_boundary':'Closure receipts are created after FILE-INVENTORY snapshot; each is covered here except this manifest cannot recursively contain its own hash.'})
    print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
