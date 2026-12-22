"""Bounded continuation of public archive; extract one cached effect member only."""
import argparse,hashlib,json,shutil,tarfile,time,urllib.request,urllib.error
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'artifact/work/research-v5/external'
OUT=ROOT/'artifact/results/research-v5/external-continuation'
PREFIX=BASE/'data.tar.gz.part-1.prefix-incomplete'
URL='https://dataverse.harvard.edu/api/access/datafile/12126210'
LIMIT=512*1024**2; WALL=150; EXTRACT=256*1024**2
TARGET='data/cn_effect_output/treatment_effects/main_embd_20/final_treatment_effects.parquet'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')
class Capped(Exception):pass
class Reader:
    def __init__(self,report):
        self.local=PREFIX.open('rb');self.remote=None;self.n=0;self.h=hashlib.sha256();self.start=time.monotonic();self.report=report
    def read(self,n=-1):
        if time.monotonic()-self.start>WALL:raise Capped('wall_seconds')
        n=min(n if n>=0 else 65536,65536)
        b=self.local.read(n)
        if b:return b
        if self.n>=LIMIT:raise Capped('new_compressed_byte_limit')
        if self.remote is None:
            offset=PREFIX.stat().st_size
            req=urllib.request.Request(URL,headers={'User-Agent':'CounterAct bounded research audit; one connection','Range':f'bytes={offset}-{offset+LIMIT-1}'})
            self.remote=urllib.request.urlopen(req,timeout=20)
            cr=self.remote.headers.get('Content-Range','')
            self.report.update(http_status=self.remote.status,content_range=cr,redirect_host=self.remote.url.split('/')[2])
            if self.remote.status!=206 or not cr.startswith(f'bytes {offset}-'):raise Capped('range_not_honored')
        b=self.remote.read(min(n,LIMIT-self.n));self.n+=len(b);self.h.update(b);return b
    def close(self):
        self.local.close()
        if self.remote:self.remote.close()
def main():
    global OUT
    ap=argparse.ArgumentParser();ap.add_argument('--attempt',type=int,default=1);args=ap.parse_args()
    if args.attempt!=1:OUT=OUT.with_name(OUT.name+'-r'+str(args.attempt))
    if OUT.exists():raise RuntimeError('Preserve prior continuation attempt')
    OUT.mkdir(parents=True)
    report={'source_url':URL,'source_sha256':sha(Path(__file__)),'prefix_sha256':sha(PREFIX),'prefix_bytes':PREFIX.stat().st_size,
            'limits':{'new_compressed_bytes':LIMIT,'wall_seconds':WALL,'extracted_member_bytes':EXTRACT},
            'free_bytes_before':shutil.disk_usage(BASE).free,'members':[],'selected':[],
            'full_archive_checksum_verified':False,'bulk_archive_stored':False,'single_connection':True}
    save('pre-analysis-manifest.json',report)
    if report['free_bytes_before']<EXTRACT+1024**3:report['status']='disk_budget_failed';save('receipt.json',report);return
    reader=Reader(report);started=time.monotonic()
    try:
        with tarfile.open(fileobj=reader,mode='r|gz') as arc:
            for m in arc:
                report['members'].append({'name':m.name,'bytes':m.size})
                if m.name!=TARGET:continue
                p=PurePosixPath(m.name)
                if not m.isfile() or p.is_absolute() or '..' in p.parts or m.size>EXTRACT:raise Capped('unsafe_or_oversized_member')
                # A short local name avoids Windows MAX_PATH while preserving archive name in the receipt.
                target=BASE/'selected-main-effects.parquet';temp=target.with_suffix(target.suffix+'.incomplete')
                target.parent.mkdir(parents=True,exist_ok=True)
                if target.exists() or temp.exists():raise Capped('preserve_existing_selected_member')
                h=hashlib.sha256();n=0
                with arc.extractfile(m) as src,temp.open('xb') as dst:
                    while True:
                        b=src.read(65536)
                        if not b:break
                        dst.write(b);h.update(b);n+=len(b)
                if n!=m.size:raise Capped('incomplete_member')
                temp.rename(target)
                import pyarrow.parquet as pq
                q=pq.ParquetFile(target)
                report['selected'].append({'path':str(target.relative_to(ROOT)),'sha256':h.hexdigest(),'bytes':n,'complete_member':True,'rows':q.metadata.num_rows,'columns':q.schema.names})
                report['status']='selected_member_complete';break
            else:report['status']='target_not_seen_before_tar_end'
    except urllib.error.HTTPError as e:report.update(status='http_failed',http_status=e.code,retry_after=e.headers.get('Retry-After'),error=str(e))
    except Exception as e:report.update(status='bounded_stop_or_error',error=repr(e))
    finally:
        reader.close();report.update(new_compressed_bytes_read=reader.n,new_compressed_stream_sha256=reader.h.hexdigest(),wall_seconds=time.monotonic()-started,
             interpretation='Complete selected member checksum only; archive transport and published full archive MD5 remain unverified. Cached estimated effects are not causal ground truth.')
        save('receipt.json',report);print(json.dumps({k:report[k] for k in ('status','new_compressed_bytes_read','wall_seconds')}),flush=True)
if __name__=='__main__':main()
