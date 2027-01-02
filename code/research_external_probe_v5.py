"""Single-connection bounded archive probe; never calls a partial file complete."""
import hashlib,json,os,tarfile,time,urllib.request,urllib.error,shutil
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifact/results/research-v5/external';WORK=ROOT/'artifact/work/research-v5/external'
URL='https://dataverse.harvard.edu/api/access/datafile/12126210'
MAX_COMPRESSED=64*1024*1024;MAX_WALL_SECONDS=45;MAX_MEMBERS=1500;MAX_EXTRACT=256*1024*1024
class LimitReached(Exception):pass
class Reader:
    def __init__(self,response,path):self.response=response;self.n=0;self.start=time.monotonic();self.file=path.open('xb');self.hash=hashlib.sha256()
    def read(self,n=-1):
        if self.n>=MAX_COMPRESSED:raise LimitReached('compressed_byte_budget')
        if time.monotonic()-self.start>MAX_WALL_SECONDS:raise LimitReached('wall_time_budget')
        n=min(n if n>=0 else 65536,65536,MAX_COMPRESSED-self.n)
        data=self.response.read(n);self.n+=len(data);self.file.write(data);self.hash.update(data);return data
    def close(self):self.file.close()
def save(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')
def main():
    if OUT.exists():raise RuntimeError('Preserve existing external probe; version another attempt')
    OUT.mkdir(parents=True);WORK.mkdir(parents=True,exist_ok=False);free=shutil.disk_usage(WORK).free
    report={'source_url':URL,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'limits':{'compressed_bytes':MAX_COMPRESSED,'wall_seconds':MAX_WALL_SECONDS,'members':MAX_MEMBERS,'extract_bytes':MAX_EXTRACT},
        'free_bytes_before':free,'single_connection':True,'bulk_archive_stored':False,'full_external_data_validated':False,'members_seen':[],'selected_files':[]}
    save(OUT/'prefetch-manifest.json',report)
    if free<MAX_COMPRESSED+MAX_EXTRACT+1024**3:report['status']='insufficient_safe_disk_budget';save(OUT/'probe.json',report);return
    headers={'User-Agent':'CounterAct-research-audit/2026-11-06 (bounded metadata probe; one connection; honor Retry-After)','Range':f'bytes=0-{MAX_COMPRESSED-1}'}
    reader=None;started=time.monotonic();total_extract=0
    try:
        with urllib.request.urlopen(urllib.request.Request(URL,headers=headers),timeout=15) as response:
            report['http_status']=response.status;report['content_range']=response.headers.get('Content-Range');report['redirect_host']=urllib.request.urlparse(response.url).hostname if hasattr(urllib.request,'urlparse') else response.url.split('/')[2]
            reader=Reader(response,WORK/'data.tar.gz.part-1.prefix-incomplete')
            with tarfile.open(fileobj=reader,mode='r|gz') as archive:
                for member in archive:
                    report['members_seen'].append({'name':member.name,'bytes':member.size,'type':member.type.decode(errors='replace') if isinstance(member.type,bytes) else str(member.type)})
                    p=PurePosixPath(member.name)
                    safe=not p.is_absolute() and '..' not in p.parts
                    wanted=member.isfile() and safe and (p.name in ('tweet_metadata.parquet','note_metadata.parquet') or ('treatment_effects' in p.parts and 'main' in p.parts and p.name=='final_treatment_effects.parquet'))
                    if wanted and member.size<=128*1024*1024 and total_extract+member.size<=MAX_EXTRACT:
                        target=WORK/'selected'/p;target.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256();n=0
                        with archive.extractfile(member) as src,target.open('xb') as dst:
                            while True:
                                data=src.read(65536)
                                if not data:break
                                dst.write(data);h.update(data);n+=len(data)
                        total_extract+=n;report['selected_files'].append({'path':str(target.relative_to(ROOT)),'bytes':n,'sha256':h.hexdigest(),'complete_member':n==member.size})
                    if len(report['members_seen'])>=MAX_MEMBERS:raise LimitReached('member_listing_budget')
            report['status']='tar_end_seen_in_probe'
    except LimitReached as e:report['status']='bounded_probe_stopped';report['reason']=str(e)
    except urllib.error.HTTPError as e:report['status']='http_access_failed';report['http_status']=e.code;report['retry_after']=e.headers.get('Retry-After');report['error']=str(e)
    except Exception as e:report['status']='probe_error_or_partial_stream';report['error']=repr(e)
    finally:
        if reader:
            reader.close();report['compressed_bytes_read']=reader.n;report['partial_prefix_sha256']=reader.hash.hexdigest()
        report['elapsed_seconds']=time.monotonic()-started;report['extracted_bytes']=total_extract
        report['interpretation']='Bounded first-part probe only; no complete archive checksum or synchronized numerical external validation is claimed. Failure/caps are preserved.'
        save(OUT/'probe.json',report)
    # Inspect only fully extracted selected Parquet members.
    import pyarrow.parquet as pq
    schemas=[]
    for record in report['selected_files']:
        if record['complete_member']:
            try:
                q=pq.ParquetFile(ROOT/record['path']);schemas.append({'path':record['path'],'rows':q.metadata.num_rows,'columns':q.schema.names})
            except Exception as e:schemas.append({'path':record['path'],'error':repr(e)})
    save(OUT/'selected-schemas.json',schemas)
    print(json.dumps({'status':report['status'],'compressed_bytes':report.get('compressed_bytes_read',0),'members':len(report['members_seen']),'selected':len(report['selected_files']),'seconds':report['elapsed_seconds']}))
if __name__=='__main__':main()
