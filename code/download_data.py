"""Download the public raw data used in the paper. Nothing here needs an account.

  python download_data.py twitter   # Twitter15/16 propagation trees (Ma et al., ACL 2017)
  python download_data.py weibo     # Weibo rumour threads (Ma et al., IJCAI 2016)
  python download_data.py cn DATE   # X Community Notes public snapshot, DATE = YYYY/MM/DD
  python download_data.py osf       # replication files of Chuai et al. on OSF (project m642d)

Every download uses one connection with a descriptive User-Agent, resumes after interruption,
and honours 429/503 with Retry-After. The Community Notes host is slow on one connection
(about 20 to 50 KB/s observed), so that download takes hours.
"""
import hashlib, os, subprocess, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


UA = "research-download/1.0 (offline academic analysis; single connection)"


def polite_download(url, out, chunk=1 << 20):
    """Single-connection download with resume. Honours 429/503 and Retry-After, never opens a
    second connection and never switches route. Slow hosts are simply slow."""
    import time, urllib.error
    while True:
        have = os.path.getsize(out) if os.path.exists(out) else 0
        req = urllib.request.Request(url, headers={"User-Agent": UA, **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=300) as r, open(out, "ab") as f:
                if have and r.status != 206:
                    raise RuntimeError("server ignored the resume request; delete the partial file and retry")
                for b in iter(lambda: r.read(chunk), b""):
                    f.write(b)
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                wait = int(e.headers.get("Retry-After", "600"))
                print(f"{e.code}: waiting {wait} s as asked", flush=True)
                time.sleep(wait)
                continue
            if e.code == 416:  # already complete
                break
            raise
    print(out, os.path.getsize(out), sha256(out), flush=True)


def main():
    what = sys.argv[1]
    if what == "twitter":
        out = os.path.join(RAW, "rumor_detection_acl2017.zip")
        polite_download("https://www.dropbox.com/s/7ewzdrbelpmrnxu/rumdetect2017.zip?dl=1", out)
        subprocess.check_call(["unzip", "-q", "-o", out, "-d", RAW])
    elif what == "weibo":
        out = os.path.join(RAW, "rumdect_weibo.zip")
        polite_download("https://www.dropbox.com/s/46r50ctrfa0ur1o/rumdect.zip?dl=1", out)
    elif what == "osf":
        d = os.path.join(RAW, "chuai_osf"); os.makedirs(d, exist_ok=True)
        for name, url in [("retweet_ts_quarter_hour_data.parquet", "https://osf.io/download/6bhz5/"),
                          ("tweet_feature_data.parquet", "https://osf.io/download/6981dd305d5909bfb1bdb428/"),
                          ("note_feature_data.parquet", "https://osf.io/download/q2ksv/")]:
            polite_download(url, os.path.join(d, name))
            import time; time.sleep(30)  # pause between files
    elif what == "cn":
        date = sys.argv[2]
        base = f"https://ton.twimg.com/birdwatch-public-data/{date}"
        d = os.path.join(RAW, "communitynotes")
        os.makedirs(d, exist_ok=True)
        polite_download(f"{base}/noteStatusHistory/noteStatusHistory-00000.zip", os.path.join(d, "noteStatusHistory-00000.zip"))
        polite_download(f"{base}/notes/notes-00000.zip", os.path.join(d, "notes-00000.zip"))


if __name__ == "__main__":
    main()
