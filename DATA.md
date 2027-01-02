# Data sources

All data are real, public and were downloaded without an account on 2026-10-05. Raw files are
not redistributed in this artifact; `code/download_data.py` and the URLs below fetch them.
Checksums are SHA-256 of the files as downloaded.

| Source | What we use | URL | Version / date | Licence or terms | SHA-256 |
|---|---|---|---|---|---|
| Chuai et al., replication data (OSF m642d) | reposts per 15 min for 36 h after creation, 253,639 posts | https://osf.io/download/6bhz5/ (`retweet_ts_quarter_hour_data.parquet`) | OSF project created 2026-02-02 | public OSF project, **no licence set** (see note) | 27ceaf5f30b3ef1ba060f04d0b5f51983a26bff7dba7a2f68082fef6f0fb5d76 |
| same | post features (creation time, followers, verified) | https://osf.io/download/6981dd305d5909bfb1bdb428/ (`tweet_feature_data.parquet`) | same | same | 6c81609c4c9c007db88e91880e9b5821753601a142a0c212e247bc2933f9aec8 |
| same | notes, classification, time first rated helpful | https://osf.io/download/q2ksv/ (`note_feature_data.parquet`) | same | same | 7cdb5ad9d8c4766c6a56f40e343edeb5c5d64d19c4f5a70673e2cabba329ba35 |
| X Community Notes public data | note status history | https://ton.twimg.com/birdwatch-public-data/2026/10/04/noteStatusHistory/noteStatusHistory-00000.zip | snapshot 2026-10-04 | X public data release for research and transparency; no explicit licence in the documentation | ced4447fbb1ee5b02c18fc5a8c7c2de2a64a30892bea2d5749bb8d20ffc9603a |
| same | notes (post ID, classification) | https://ton.twimg.com/birdwatch-public-data/2026/10/04/notes/notes-00000.zip | snapshot 2026-10-04 | same | a18087d9c99efc61cdad84d97abd307140d5788d648f19817fed4339836214de |
| Twitter15/16 propagation trees (Ma, Gao, Wong, ACL 2017) | per-event delays, 4-class labels | https://www.dropbox.com/s/7ewzdrbelpmrnxu/rumdetect2017.zip?dl=1 | archive dated 2021-01-04 | released by the authors for research; no explicit licence; user and tweet IDs only, no content beyond source text | 57059e5a0317280b84d60a189c8d8aa5a0beaf811679e2cbd1c97dee5d265156 |
| Weibo rumour threads (Ma et al., IJCAI 2016) | repost timestamps, rumour label | https://www.dropbox.com/s/46r50ctrfa0ur1o/rumdect.zip?dl=1 | archive dated 2018-11-20 | released by the authors for research; no explicit licence | eadb8d0dd53885a7c8caac7818e7f1c13b4a67e7b5fc2112fa6fa375a88b1c5f |

Notes
- Licence status. None of the four sources carries an explicit open licence (the OSF project of
  Chuai et al. has no licence field). We use them for offline, aggregate, non-commercial research,
  cite the creators, and ship no raw file and no per-post record.
- The OSF inputs used in the analysis correspond to the checksums above.
- Post IDs in the OSF release are anonymised integers, so the release cannot be joined to X's
  public Community Notes tables. Note timing for the panel comes from the release's own note table.
- We use only timestamps, counts, follower counts, verification flags and labels. No post text is used.
- Twitter15/16 and Weibo: each user is counted once per cascade, at their earliest event.
- Note-writing times (`note_date_created`) from the OSF note table define when a post enters the queue.
- Checked and not used: Harvard Dataverse doi:10.7910/DVN/K0RQTM (Slaughter et al., CC BY-NC-SA 4.0,
  5.6 GB, 15-minute likes/views/reposts/replies; only partially downloaded for inspection); Zenodo 16761304 (notes and
  ratings only, no engagement series); FakeNewsNet (tweet IDs only).
- Running [prep_x.py](code/prep_x.py) on the OSF inputs creates `results/prep_x_stats.json` locally.
  We recover a median note delay of 18.15 h, a mean of 62.9 h and 13.5% of notes shown before
  5.75 h. The source study reports 18.1 h, 61.4 h and 13.5%, respectively.

## Data acquisition (2026-10-05)

- The Twitter15/16 and Weibo archives were downloaded from their original release links.
- The X Community Notes snapshots were downloaded with concurrent HTTP range requests. The single-connection protocol was adopted on 2026-10-06. For new collections, the Community Notes downloader in [code/download_data.py](code/download_data.py) uses one connection, a descriptive User-Agent and Retry-After handling.
- OSF returned HTTP 429 for later requests to auxiliary files after the three analysis inputs had been downloaded. Those auxiliary requests were not retried, and the analysis excludes those files.
