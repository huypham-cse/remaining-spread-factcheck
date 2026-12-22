"""Read-only exhaustive workspace inventory and parameter/requirement candidate audit.

Writes exclusively to a NEW audit directory. Does not import project code, load
pickled models, fit models, extract archives or mutate existing project files.
All file paths are frozen before output creation; end-of-run deltas are explicit.
"""
import argparse
import ast
import collections
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tarfile
import time
import zipfile

ROOT=Path(__file__).resolve().parents[4]
PROJECT=ROOT/'WSDM-10-CounterAct/WSDM-10-CounterAct'
DEFAULT_OUT=ROOT/'revision-work/EXECUTION-v5'
OUTPUT_NAMES={'FILE-INVENTORY.json','ARCHIVE-INVENTORY.json','DATA-SCHEMAS.json','PARAMETER-REGISTRY.json',
              'MD-READ-RECEIPT.json','PRESERVATION.json','REQUIREMENTS-MAP.md','AUDIT-SUMMARY.json','OUTPUT-MANIFEST.json'}
ID_RX=re.compile(r'(?<![A-Za-z0-9_])(?:A\d{1,2}|B\d{1,2}|R\d{1,2}(?:\.\d{1,2})?[a-z]?|[ENPIQ]\d{2}|P[012])(?![A-Za-z0-9_])')
NEED_RX=re.compile(r'\b(must|required|shall|pending|unresolved|failed|unsupported|not done|do not|never|before|gate|stop|no.go|preserv|freeze|frozen)\b',re.I)
META_RX=re.compile(r'seed|split|cutoff|horizon|window|budget|capacity|lag|rho|alpha|beta|gamma|theta|learner|model|loss|fold|draw|boot|rep|config|protocol|bound|tol|threshold|age|bin|eligible|count|n_|^n$|param|training|sample|role|clip|calibrat|method|scope|design|epoch|simulation|iteration|learning|thread|version|feature|estimand|support',re.I)
PRIVATE_RX=re.compile(r'(^|[./_])(ids?|matches|rows|indices|offsets|times_min|post_ids|tweet_ids)([./_]|$)',re.I)


def now():return dt.datetime.now(dt.timezone.utc).isoformat()


def rel(p):
    try:return p.relative_to(ROOT).as_posix()
    except ValueError:return str(p)


def digest_stream(f):
    h=hashlib.sha256();n=0
    while True:
        b=f.read(4*1024*1024)
        if not b:break
        h.update(b);n+=len(b)
    return h.hexdigest(),n


def sha(p):
    with p.open('rb') as f:return digest_stream(f)[0]


def write_json(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)


def snapshot():
    """No hidden-name exclusion and no external reparse-directory traversal."""
    files=[];directories=[];errors=[];stack=[ROOT]
    while stack:
        d=stack.pop()
        try:entries=sorted(os.scandir(d),key=lambda x:x.name)
        except OSError as e:errors.append({'path':rel(d),'error':repr(e)});continue
        for ent in entries:
            p=Path(ent.path)
            try:
                s=ent.stat(follow_symlinks=False)
                reparse=bool(getattr(s,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',1024))
                link=ent.is_symlink() or (reparse and ent.is_dir(follow_symlinks=False))
                hidden=bool(getattr(s,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_HIDDEN',2)) or ent.name.startswith('.')
                rec={'path':rel(p),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'hidden_or_dot_name':hidden,
                     'file_attributes':getattr(s,'st_file_attributes',None)}
                if link:
                    rec.update(entry_type='symlink_or_reparse_reference',link_target=os.readlink(p))
                    files.append(rec)
                elif ent.is_dir(follow_symlinks=False):
                    directories.append(rec);stack.append(p)
                elif ent.is_file(follow_symlinks=False):
                    rec['entry_type']='regular_file';files.append(rec)
                else:rec['entry_type']='other';files.append(rec)
            except OSError as e:errors.append({'path':rel(p),'error':repr(e)})
    return sorted(files,key=lambda x:x['path']),sorted(directories,key=lambda x:x['path']),errors


def archive_members(p):
    out=[]
    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            for i,info in enumerate(z.infolist()):
                r={'member_index':i,'name':info.filename,'is_directory':info.is_dir(),
                   'bytes':info.file_size,'compressed_bytes':info.compress_size,'crc32':f'{info.CRC:08x}',
                   'compression_type':info.compress_type,'encrypted':bool(info.flag_bits&1),
                   'unsafe_extraction_name':Path(info.filename).is_absolute() or '..' in Path(info.filename).parts,
                   'nested_archive_opaque':info.filename.lower().endswith(('.zip','.tar','.tgz','.gz','.7z','.npz'))}
                if not info.is_dir():
                    try:
                        with z.open(info) as f:r['sha256'],r['bytes_streamed']=digest_stream(f)
                        r['size_verified']=r['bytes_streamed']==info.file_size
                    except Exception as e:r['error']=repr(e)
                out.append(r)
        return {'format':'ZIP','members':out,'nested_archives_recursively_opened':False}
    if p.suffix.lower() in {'.tar','.tgz','.gz','.bz2','.xz'} and tarfile.is_tarfile(p):
        with tarfile.open(p,'r:*') as z:
            for i,m in enumerate(z):
                r={'member_index':i,'name':m.name,'bytes':m.size,'type':m.type.decode(errors='replace'),
                   'link_target':m.linkname,'is_regular_file':m.isfile()}
                if m.isfile():
                    f=z.extractfile(m)
                    with f:r['sha256'],r['bytes_streamed']=digest_stream(f)
                out.append(r)
        return {'format':'TAR','members':out,'nested_archives_recursively_opened':False}
    return {'format':'unsupported_archive','error':'No supported parser; opaque file SHA256 retained'}


def npy_header(f):
    import numpy as np
    version=np.lib.format.read_magic(f)
    shape,fortran,dtype=np.lib.format._read_array_header(f,version)
    return {'format_version':list(version),'shape':list(shape),'dtype':str(dtype),
            'dtype_descriptor':repr(dtype.descr) if dtype.fields else None,'fortran_order':fortran,
            'rows_first_axis':int(shape[0]) if shape else None,'contains_python_objects':bool(dtype.hasobject),
            'payload_loaded':False}


def schemas(p):
    suffix=p.suffix.lower()
    if suffix=='.npz':
        with zipfile.ZipFile(p) as z:
            members=[]
            for info in z.infolist():
                r={'array_member':info.filename,'bytes':info.file_size}
                if info.filename.endswith('.npy'):
                    try:
                        with z.open(info) as f:r.update(npy_header(f))
                    except Exception as e:r['error']=repr(e)
                else:r['note']='Non-NPY member; not interpreted as an array'
                members.append(r)
            return {'format':'NPZ','arrays':members,'records_or_array_payloads_released':False}
    if suffix=='.npy':
        with p.open('rb') as f:return {'format':'NPY',**npy_header(f)}
    if suffix=='.parquet':
        import pyarrow.parquet as pq
        pf=pq.ParquetFile(p);md=pf.metadata
        return {'format':'Parquet','rows':md.num_rows,'row_groups':md.num_row_groups,'columns':md.num_columns,
                'created_by':md.created_by,'schema':str(pf.schema_arrow),
                'fields':[{'name':f.name,'type':str(f.type),'nullable':f.nullable} for f in pf.schema_arrow],
                'row_group_row_counts':[md.row_group(i).num_rows for i in range(md.num_row_groups)],
                'row_payloads_read':False}
    return None


def expression(node,source):
    return ast.get_source_segment(source,node) or ast.unparse(node)


def literal_info(node):
    try:
        v=ast.literal_eval(node)
        def clean(x):
            if isinstance(x,float) and not math.isfinite(x):return {'nonfinite_literal':repr(x)}
            if isinstance(x,(bytes,complex,set)):return repr(x)
            if isinstance(x,(list,tuple)):return [clean(a) for a in x]
            if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
            return x
        return {'resolution':'literal_static','literal_value':clean(v)}
    except (ValueError,TypeError,SyntaxError,RecursionError,MemoryError):
        return {'resolution':'dynamic_or_requires_symbol_environment','literal_value':None}


def python_parameters(path,source):
    rows=[];errors=[]
    try:tree=ast.parse(source,filename=str(path))
    except SyntaxError as e:return [],[{'path':rel(path),'error':repr(e)}]
    parents={child:node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    def scope(n):
        names=[]
        while n in parents:
            n=parents[n]
            if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):names.append(n.name)
        return '.'.join(reversed(names)) or '<module>'
    def add(kind,node,value,name=None,**extra):
        rows.append({'source':rel(path),'line':getattr(node,'lineno',None),'end_line':getattr(node,'end_lineno',None),
            'scope':scope(node),'kind':kind,'name':name,'expression':expression(value,source),**literal_info(value),**extra})
    for n in ast.walk(tree):
        if isinstance(n,ast.Assign):
            for target in n.targets:add('assignment',n,n.value,expression(target,source))
        elif isinstance(n,ast.AnnAssign) and n.value is not None:add('annotated_assignment',n,n.value,expression(n.target,source))
        elif isinstance(n,ast.AugAssign):add('augmented_assignment',n,n.value,expression(n.target,source),operator=type(n.op).__name__)
        elif isinstance(n,ast.NamedExpr):add('named_expression',n,n.value,expression(n.target,source))
        elif isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.Lambda)):
            pos=n.args.posonlyargs+n.args.args
            for arg,default in zip(pos[-len(n.args.defaults):],n.args.defaults):
                add('function_default',default,default,arg.arg,function=getattr(n,'name','<lambda>'))
            for arg,default in zip(n.args.kwonlyargs,n.args.kw_defaults):
                if default is not None:add('function_keyword_default',default,default,arg.arg,function=getattr(n,'name','<lambda>'))
        elif isinstance(n,(ast.For,ast.AsyncFor)):
            add('loop_iterable',n,n.iter,expression(n.target,source))
        elif isinstance(n,ast.comprehension):
            add('comprehension_iterable',n.iter,n.iter,expression(n.target,source))
        elif isinstance(n,ast.Call):
            function=expression(n.func,source)
            for kw in n.keywords:add('call_keyword',kw.value,kw.value,kw.arg or '**kwargs',called_function=function)
            if re.search(r'learner|Regressor|Ridge|Classifier|KFold|RandomState|default_rng|\.fit$',function):
                for j,arg in enumerate(n.args):add('model_rng_or_fit_positional_argument',arg,arg,str(j),called_function=function)
            if function.endswith('add_argument'):
                named={k.arg:k.value for k in n.keywords}
                rows.append({'source':rel(path),'line':n.lineno,'kind':'CLI_argument_definition','scope':scope(n),
                    'flags':[expression(a,source) for a in n.args],'explicit_default':'default' in named,
                    'default_expression':expression(named['default'],source) if 'default' in named else '(implicit argparse/action/parser default; inspect actions and set_defaults)',
                    'resolution':'explicit_expression' if 'default' in named else 'implicit_dynamic_requires_parser_context',
                    'definition':expression(n,source)})
        elif isinstance(n,ast.Constant) and isinstance(n.value,(int,float,complex)) and not isinstance(n.value,bool):
            add('numeric_literal_candidate_not_necessarily_parameter',n,n)
    return rows,errors


def scalar_safe(value,pointer):
    if isinstance(value,float) and not math.isfinite(value):return {'nonfinite_json':repr(value)}
    if isinstance(value,str) and (PRIVATE_RX.search(pointer) or re.fullmatch(r'\d{15,}',value)):
        return {'withheld_identifier_value_sha256':hashlib.sha256(value.encode()).hexdigest(),'characters':len(value)}
    return value


def json_parameters(path,data):
    records=[];containers=[]
    config=path.name in {'config.json','canonical_config.json'} or any(x in path.name.lower() for x in ('config','protocol','manifest','binding'))
    provenance_keys={'files','restored_file_hashes','source_hashes','input_sha256','source_and_inputs','prior_outputs','source_inputs','inputs','output_hashes','paths'}
    def walk(x,pointer='',is_meta=False):
        if isinstance(x,dict):
            for key,val in x.items():
                ptr=pointer+'/'+str(key).replace('~','~0').replace('/','~1')
                if key in provenance_keys and isinstance(val,(dict,list)):
                    containers.append({'pointer':ptr,'kind':'provenance_container','items':len(val),'values_not_parameter_settings':True});continue
                walk(val,ptr,is_meta or bool(META_RX.search(str(key))))
        elif isinstance(x,list):
            if PRIVATE_RX.search(pointer) or len(x)>64:
                containers.append({'pointer':pointer,'kind':'array_not_expanded','length':len(x),
                    'reason':'identifier/privacy or long outcome/weight/record vector; not scalar parameter metadata',
                    'nested_types':dict(collections.Counter(type(v).__name__ for v in x))});return
            for j,val in enumerate(x):walk(val,pointer+'/'+str(j),is_meta)
        elif config or is_meta:
            records.append({'source':rel(path),'json_pointer':pointer,'kind':'json_configuration_or_metadata_candidate',
                'classification':'configuration_candidate' if config else 'result_metadata_candidate_not_necessarily_input_parameter',
                'resolution':'stored_scalar_not_proof_of_runtime_use','value':scalar_safe(x,pointer)})
    walk(data)
    return records,containers


def classify_md(path,source):
    r=rel(path);name=path.name
    historical={'REVISION-PLAN.md','REVISION-TRACKER.md','REVISION-SUMMARY.md','REVIEW-STATUS.md',
        'PLAN-REVIEW.md','RESULTS-REVIEW.md','FINAL-REVIEW.md','CLAIM-EVIDENCE.md','REVIEW-RESPONSE.md','EVIDENCE-AUDIT.md','BUILD-QA.md','ANALYSIS-PROTOCOL.md','REVISION-20261105.md','REVISION-README.md'}
    if name=='AGENTS.md':return 'applicable_local_instructions'
    if 'rejected' in r or name in historical:return 'historical_superseded_or_rejected_workflow_do_not_reactivate'
    if name=='review.md':return 'canonical_review_requirements_or_duplicate_copy_simulated_author_feedback'
    if name in {'ACCEPTANCE-PLAN-v2.md','ACCEPTANCE-TRACKER-v2.md','FOLLOW-UP-PLAN-v3.md','RESEARCH-PLAN-v4.md'}:return 'active_framework_or_successive_plan_at_snapshot_not_new_execution_authorization'
    if name in {'V2-NEXT-EXPERIMENT-PROTOCOL.md','V2-SCALE-COMPARISON.md','RESEARCH-PILOT-PROTOCOL-20261106.md','A2-A3-POST-PROTOCOL.md','A3-BALANCE-PROTOCOL.md'}:return 'frozen_protocol_for_named_completed_or_planned_analysis_read_version_scope'
    if name=='STATUS.md':return 'release_warning_old_zip_not_current_submission'
    if name in {'DATA.md','PROOFS.md'}:return 'original_data_or_theory_scope_constraints'
    if name=='README.md':return 'mixed_index_provenance_and_legacy_commands_read_banner_before_execution'
    if name.startswith(('A2','A3','A4','A5','A6','V2-CPU','RESEARCH-FINDINGS','RESEARCH-EVIDENCE','RESEARCH-METHODS','RESEARCH-POLICY')):return 'research_or_execution_evidence_not_automatic_paper_integration'
    if name.endswith('CRITIQUE-v2.md'):return 'independent_design_review_with_later_addenda_precedence'
    return 'context_or_audit_evidence_requires_named_source_version_not_automatic_command'


def markdown_audit(files):
    documents=[];requirements=collections.defaultdict(list);normative=[]
    for f in files:
        if Path(f['path']).suffix.lower()!='.md':continue
        p=ROOT/f['path'];source=p.read_text(encoding='utf-8-sig',errors='replace');lines=source.splitlines()
        headings=[];section=''
        for i,line in enumerate(lines,1):
            if line.lstrip().startswith('#'):
                section=line.lstrip('# ').strip();headings.append({'line':i,'heading':section})
            ids=sorted(set(ID_RX.findall(line)))
            for key in ids:requirements[key].append({'source':f['path'],'line':i,'section':section,'text':line})
            if NEED_RX.search(line) or re.match(r'\s*[-*]\s+\[[ xX]\]',line):
                normative.append({'source':f['path'],'line':i,'section':section,'requirement_ids':ids,'text':line})
        documents.append({'path':f['path'],'sha256':f.get('sha256'),'classification':classify_md(p,source),
            'line_count':len(lines),'character_count':len(source),'headings':headings,'full_text_read':True,
            'full_text':source,'normative_lines':sum(1 for x in normative if x['source']==f['path'])})
    return documents,dict(requirements),normative


def preservation(files):
    current={f['path']:f for f in files};basepath=ROOT/'revision-work/baseline-manifest-20261105.json'
    baseline=json.loads(basepath.read_text(encoding='utf-8-sig'));checks=[]
    project_prefix=PROJECT.relative_to(ROOT).as_posix()+'/'
    for old in baseline['files']:
        key=project_prefix+old['path'];cur=current.get(key)
        checks.append({'path':key,'baseline_sha256':old['sha256'],'current_sha256':cur.get('sha256') if cur else None,
            'status':'missing' if cur is None else 'match' if cur.get('sha256')==old['sha256'] else 'changed'})
    restore=json.loads((ROOT/'revision-work/MANUSCRIPT-RESTORE-20261105.json').read_text(encoding='utf-8-sig'))
    restored=[]
    for path,h in restore['restored_file_hashes'].items():
        key=project_prefix+path;cur=current.get(key)
        restored.append({'path':key,'expected_sha256':h,'actual_sha256':cur.get('sha256') if cur else None,
                         'match':bool(cur and cur.get('sha256')==h)})
    return {'baseline_source':rel(basepath),'baseline_source_sha256':sha(basepath),
        'baseline_counts':dict(collections.Counter(x['status'] for x in checks)),'baseline_checks':checks,
        'restored_checks':restored,'restored_all_match':all(x['match'] for x in restored),
        'original_figure_expected_sha256':restore['original_figure_sha256'],
        'note':'Known preexisting documentation changes remain changes; they are not silently excused. Audit writes only new paths.'}


KNOWN_GATES={
 'A0':('complete; continuous lock','30 restored files and all figures must still hash-match baseline'),
 'A1':('design review complete for frozen v2 only','new research/execution phases need their own reviewed version'),
 'A2':('implemented; scientific concern open','three corrections retained; independent count calibration failure and estimator disagreement unresolved'),
 'A3':('implemented; inconclusive','temporal 12366 targets do not replace full26523; GBM week range includes0'),
 'A4':('implemented; validity unresolved','undercoverage and sparse landmark overlap; no automatic RATE/AIPW or full-pipeline CI'),
 'A5':('implemented; archive reproduction failed','use queue-r2 shape lineage;50/500 failures persist; no automatic waiver'),
 'A6':('complete for v2; no grade upgrade','two reviewer memos retain weak reject for unchanged manuscript'),
 'A7':('pending','minimal evidence-backed integration only; original figure lock; Figure1 internal wording remains constrained'),
 'A8':('pending','final paper QA, venue/template/anonymity and corresponding allowlisted release not yet complete'),
 'B0':('CPU evidence preservation complete at v2 snapshot','new files must be appended without replacing old receipts'),
 'B1':('conditional contribution decision recorded','wording and integration still pending'),
 'B2':('pending','full26523 retrospective bridge protocol/results; complete chronological training impossible for earliest targets'),
 'B3':('investigation complete; cause unresolved','follower-stress invocation/rho lineage unavailable; deterministic new scenario must be separately versioned'),
 'B4':('unresolved','conditional sensitivity, finite-cohort and population/causal inference remain distinct'),
 'B5':('pending A7','original figures stay fixed; legacy plot numbers cannot be relabeled as new primary'),
 'B6':('pending A8','no final revised PDF/release certified'),
 'R0':('research source/coverage audit complete','targeted primary literature is not systematic proof of novelty'),
 'R1a':('single-seed pilot implemented','94.13% incremental gain recovered at10%; residual week range includes0; no equivalence'),
 'R1b':('pending at pre-v5 plan snapshot','five reduced-model refits and month/leverage diagnostics before claiming stable finding'),
 'R1c':('conditional pending','acceleration/history model only under predeclared residual-signal branch'),
 'R2':('design proposal; pending known-truth study','R/N/D/Q/E role separation, exact error identity, separate matching and randomized orthogonal estimands'),
 'R3a':('timing feasibility complete; causal protocol pending','time zero, incident initiation/deferral, prefix availability and follow-up must be fixed'),
 'R3b':('pending','outcome-blind overlap specifically in discordant selection sets; no force clipping'),
 'R3c':('pending','paired orthogonal score and dependence/rank assumptions require derivation and simulation'),
 'R4':('external metadata feasibility complete; numeric audit pending','bulk dataset not yet downloaded; code/data/software correction version and ID selfjoin required'),
 'R5':('pending A7/A8','contribution selection, bridges/lineage, minimal integration, independent re-review and QA')}


def requirements_md(documents,requirements,normative,preserve,summary):
    s=['# Execution v5 requirements and non-completion map','',
       f"Snapshot: {summary['snapshot_utc']}. This report reads all {len(documents)} Markdown paths in the frozen file list, including historical/rejected copies. Full text and every extracted requirement occurrence are in MD-READ-RECEIPT.json; no source Markdown was modified.",'',
       '## Precedence and instruction coverage','',
       'Current user instructions govern: CPU first, comprehensive plan then execution, preserve every evidence lineage, original manuscript/figures remain locked. New v5 outputs are an audit snapshot, not permission to reactivate historical rewrite/asset/release commands. Later approved per-phase protocols may refine execution, but cannot silently rewrite frozen earlier evidence. No AGENTS.md was found in the scanned workspace or inspected ancestor locations unless listed below. Tool/developer/session instructions remain applicable independently of local files.','',
       '## Explicit current phase gates','',
       '| ID | Snapshot state | Gate / thing not yet done |','|---|---|---|']
    for k,(status,gate) in KNOWN_GATES.items():s.append(f'| {k} | {status} | {gate} |')
    s+=['','These are human-curated snapshot interpretations of ACCEPTANCE-TRACKER-v2.md, FOLLOW-UP-PLAN-v3.md, RESEARCH-PLAN-v4.md and the named evidence receipts. They do not override future explicit protocol review or imply all claimed results were rerun by this audit.','',
        '## Every named requirement identifier found in Markdown','',
        '| ID | Occurrences | Source links / first specification | Completion boundary |','|---|---:|---|---|']
    for k,occ in sorted(requirements.items(),key=lambda x:(x[0][0],x[0])):
        refs=[]
        for o in occ:
            label=f"{o['source']}:{o['line']}"
            if label not in refs:refs.append(label)
        first=occ[0]['text'].replace('|','/').strip()[:190]
        status=KNOWN_GATES.get(k,('not automatically closed','review/source requirement; inspect full occurrences and execution evidence before marking resolved'))[1]
        s.append(f"| {k} | {len(occ)} | {'; '.join('`'+r+'`' for r in refs[:4])}; {first} | {status} |")
    s+=['','## Markdown source coverage and precedence classification','',
        '| Source | Lines | Classification | SHA256 |','|---|---:|---|---|']
    for d in documents:s.append(f"| `{d['path']}` | {d['line_count']} | {d['classification']} | `{d['sha256']}` |")
    s+=['','## Remaining review and user-constraint conflicts','',
        '- Original review P0/P1/P2 checklist remains mapped, not rewritten as completed. Source lineage, independent correction, direct placebo gradients, uncertainty, proportionality scope, published-source updates and paired strong-baseline gaps still need exact paper-level integration.',
        '- Figure lock overrides the old instruction to regenerate figures. Figure1 internal causal wording is not fixed; unchanged Figure2 stays a legacy numerical lineage. Do not relabel old graphics as newly generated primary evidence.',
        '- Original full26523, full104545 queue/20cells, Twitter/Weibo and synthetic breadth stays preserved. Temporal12366 and two focused shape cells are supplemental; no automatic full-cohort bridge or prospective identification.',
        '- Original code includes fallback and result/manuscript-overwriting generators. Historical commands are evidence only; execute output-directed new wrappers. No old build/release or rejected schematic workflow is activated by this audit.',
        '- Counterfactual accuracy, conditional null/sensitivity checks and training separation do not establish exchangeability, nominal coverage, or real-system moderation benefit. All negative linear, sparse overlap, undercoverage and stress mismatch results remain evidence.',
        '- R1 pilot improvement fraction varies by budget and distribution; no equivalence margin or stable refit conclusion is yet established. New known-truth qualification must split identities, freeze rules before final audit and keep estimands separate.',
        '- External separately authored estimated effects are not known truth or necessarily independent cohorts. Data/code/software-correction versions, terms, within-source ID joins and available pre-decision histories remain gates.',
        '- Raw/per-post IDs, matches, arrays and private caches are inventoried locally but are not authorized for public release. No row values are included in schema metadata.',
        '', '## Preservation and anticipated audit limits','',
        f"- Baseline {preserve['baseline_counts']}; restored file checks all match={preserve['restored_all_match']}. PRESERVATION.json lists every baseline member and change, with no automatic exception.",
        '- File list is frozen BEFORE new audit outputs. End-of-run added/changed/deleted files are recorded separately; concurrently created files are not falsely called part of the earlier snapshot. No self-hash recursion is attempted.',
        '- SHA256 proves bytes, not semantic correctness. Python AST collects all assignments/defaults/keywords/iterables/literals as candidates; expressions dependent on data, imported configuration, environment or runtime execution remain explicitly unresolved. Fitted model internals are opaque hash-bound checkpoints, not statically enumerated coefficients.',
        '- JSON result metadata is distinguished from input settings. Identifier vectors, long outcome/weight arrays and provenance-hash maps are summarized rather than released as parameter values. Full source files remain bound by hash.',
        '- Archive entries have individual metadata/hashes without extraction. Nested archives are opaque members; their internal recursive contents are not silently claimed inspected. NPZ arrays use NPY headers only, Parquet uses schema/footer metadata, object arrays are not deserialized.',
        '- Static parsing cannot certify runtime-effective options or guarantee all scientific parameter names were semantically recognized. The registry deliberately records non-parameter numeric candidates too; source-line text and classifications make this limitation reviewable.',
        '- Audit does not train, rerun scientific experiments, improve review scores, inspect a final future manuscript layout or certify a new release. Runtime logs, failures and concurrent file changes are explicit in AUDIT-SUMMARY.json.','']
    return '\n'.join(s)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,default=DEFAULT_OUT)
    args=ap.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT):raise ValueError('Audit output must stay inside workspace')
    if out.exists() and any((out/n).exists() for n in OUTPUT_NAMES):raise FileExistsError('Refusing to overwrite existing audit outputs')
    started=time.perf_counter();stamp=now();files,dirs,scan_errors=snapshot()
    # No outputs existed at the snapshot. Output creation begins only here.
    out.mkdir(parents=True,exist_ok=True);errors=[];archives=[];data_schemas=[];parameters=[];json_docs=[];text_candidates=[];source_counts=collections.Counter()
    for i,f in enumerate(files):
        p=ROOT/f['path']
        try:
            if f['entry_type']=='symlink_or_reparse_reference':
                f['sha256']=hashlib.sha256(f['link_target'].encode()).hexdigest();f['sha256_kind']='link_target_text_not_target_bytes';continue
            if f['entry_type']!='regular_file':f['sha256']=None;continue
            f['sha256']=sha(p);after=p.stat();f['stable_during_hash']=after.st_size==f['bytes'] and after.st_mtime_ns==f['mtime_ns']
            if p.suffix.lower() in {'.zip','.npz','.whl','.tar','.tgz','.gz','.bz2','.xz','.7z'}:
                try:
                    print(json.dumps({'event':'archive_start','path':f['path'],'bytes':f['bytes']}),flush=True)
                    a=archive_members(p);a.update(path=f['path'],sha256=f['sha256']);archives.append(a)
                    print(json.dumps({'event':'archive_done','path':f['path'],'members':len(a.get('members',[])),'seconds':time.perf_counter()-started}),flush=True)
                except Exception as e:errors.append({'path':f['path'],'phase':'archive','error':repr(e)})
            if p.suffix.lower() in {'.npz','.npy','.parquet'}:
                try:data_schemas.append({'path':f['path'],'sha256':f['sha256'],**schemas(p)})
                except Exception as e:errors.append({'path':f['path'],'phase':'schema','error':repr(e)})
            suffix=p.suffix.lower()
            if suffix=='.py':
                source=p.read_text(encoding='utf-8-sig',errors='replace');rows,errs=python_parameters(p,source)
                parameters.extend(rows);errors.extend(errs);source_counts['python_files']+=1
            elif suffix=='.json':
                try:
                    raw=p.read_text(encoding='utf-8-sig',errors='replace');data=json.loads(raw)
                    if '/data/raw/' in f['path']:
                        json_docs.append({'path':f['path'],'sha256':f['sha256'],'raw_data_values_not_released':True,'top_level_type':type(data).__name__});continue
                    rows,containers=json_parameters(p,data);parameters.extend(rows)
                    json_docs.append({'path':f['path'],'sha256':f['sha256'],'candidate_scalar_count':len(rows),'container_summaries':containers})
                except Exception as e:errors.append({'path':f['path'],'phase':'json_parameters','error':repr(e)})
            elif suffix in {'.md','.tex','.bib','.sh','.ini','.cfg','.toml','.yaml','.yml'} or p.name.lower().startswith('requirements') or (suffix in {'.txt','.log','.jsonl'} and '/results/' in f['path']):
                source=p.read_text(encoding='utf-8-sig',errors='replace');source_counts['text_parameter_sources']+=1
                for line_no,line in enumerate(source.splitlines(),1):
                    if ((re.search(r'\d',line) and (META_RX.search(line) or '=' in line or '\\newcommand' in line)) or
                        p.name.lower().startswith('requirements')):
                        text_candidates.append({'source':f['path'],'line':line_no,'kind':'documentation_config_log_parameter_candidate',
                            'expression':line,'resolution':'textual_claim_or_dependency_specification_not_runtime_verification'})
            if (i+1)%250==0:print(json.dumps({'event':'files_scanned','count':i+1,'total':len(files),'seconds':time.perf_counter()-started}),flush=True)
        except Exception as e:errors.append({'path':f['path'],'phase':'file','error':repr(e)})
    documents,reqs,normative=markdown_audit(files)
    preserve=preservation(files)
    summary={'snapshot_utc':stamp,'root':str(ROOT),'files':len(files),'directories':len(dirs),
        'total_bytes':sum(f['bytes'] for f in files),'markdown_paths_read':len(documents),
        'markdown_unique_contents':len({d['sha256'] for d in documents}),'markdown_characters_read':sum(d['character_count'] for d in documents),
        'archive_count':len(archives),'archive_members':sum(len(a.get('members',[])) for a in archives),
        'schema_files':len(data_schemas),'parameter_candidates':len(parameters),'text_parameter_candidates':len(text_candidates),
        'python_source_counts':dict(source_counts),'dynamic_parameter_candidates':sum(p.get('resolution')=='dynamic_or_requires_symbol_environment' for p in parameters),
        'normative_lines':len(normative),'requirement_ids':len(reqs),'baseline_counts':preserve['baseline_counts'],
        'restored_all_match':preserve['restored_all_match'],'unstable_files':[f['path'] for f in files if f.get('stable_during_hash') is False],
        'errors':errors,'snapshot_errors':scan_errors,'no_scientific_execution_performed':True,
        'semantic_scope':'exhaustive file bytes and mechanical candidate extraction; not a proof all runtime values are statically knowable'}
    write_json(out/'FILE-INVENTORY.json',{'snapshot_utc':stamp,'root':str(ROOT),'files':files,'directories':dirs,'errors':scan_errors,
        'self_hash_policy':'file list frozen before audit output creation; future output files excluded from the snapshot, retained in output manifest'})
    write_json(out/'ARCHIVE-INVENTORY.json',{'archives':archives,'nested_archive_policy':'opaque archive members hashed; no recursive extraction or nested expansion','all_regular_member_hashes_requested':True})
    write_json(out/'DATA-SCHEMAS.json',{'scope':'headers/footer schemas only; no raw records or array payloads released','files':data_schemas})
    write_json(out/'PARAMETER-REGISTRY.json',{'scope':'overcomplete static candidates; not all numeric literals are operational hyperparameters','python_and_json_candidates':parameters,
        'textual_candidates':text_candidates,'json_document_coverage':json_docs,'source_counts':dict(source_counts),
        'unresolved_policy':'data/import/environment/call-dependent values remain expressions with source lines; no execution/eval of project source',
        'opaque_fitted_checkpoints':[{'path':f['path'],'sha256':f.get('sha256'),'bytes':f['bytes'],'reason':'no pickle/joblib deserialization or model execution during read-only audit'} for f in files if Path(f['path']).suffix.lower() in {'.pkl','.pickle','.joblib'}]})
    write_json(out/'MD-READ-RECEIPT.json',{'documents':documents,'all_requirement_occurrences':reqs,'all_normative_lines':normative,
        'classification_rule':'full Markdown texts were read; provenance classification is explicit and does not activate embedded historical commands'})
    write_json(out/'PRESERVATION.json',preserve)
    with (out/'REQUIREMENTS-MAP.md').open('x',encoding='utf-8') as f:f.write(requirements_md(documents,reqs,normative,preserve,summary))
    end_files,_,end_errors=snapshot();old={f['path']:f for f in files};end={f['path']:f for f in end_files}
    own_paths={rel(out/n) for n in OUTPUT_NAMES}
    added=[p for p in end if p not in old and p not in own_paths]
    deleted=[p for p in old if p not in end]
    changed=[p for p in old if p in end and (old[p]['bytes']!=end[p]['bytes'] or old[p]['mtime_ns']!=end[p]['mtime_ns'])]
    delta_records=[]
    for p in added+changed:
        rec=end[p]
        if rec['entry_type']=='regular_file':
            try:rec['sha256']=sha(ROOT/p)
            except OSError as e:rec['hash_error']=repr(e)
        delta_records.append(rec)
    summary.update(finished_utc=now(),wall_seconds=time.perf_counter()-started,
        concurrent_delta={'new_non_audit_files':added,'deleted_snapshot_files':deleted,'changed_snapshot_files':changed,'new_or_changed_metadata':delta_records,'end_scan_errors':end_errors},
        own_output_directory=rel(out))
    write_json(out/'AUDIT-SUMMARY.json',summary)
    output_hashes={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in out.iterdir() if p.is_file()}
    write_json(out/'OUTPUT-MANIFEST.json',{'source_sha256':sha(Path(__file__)),'files':output_hashes,'self_hash_not_included':True})
    print(json.dumps({k:v for k,v in summary.items() if k not in {'errors','concurrent_delta'}},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
