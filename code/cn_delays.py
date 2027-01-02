"""Empirical note-delay distribution from the X Community Notes public data.

Delay = time from post creation (decoded from the post's snowflake ID) to the moment a note
on that post first reached the status CURRENTLY_RATED_HELPFUL, taking the earliest such note
per post, for notes that classify the post as misinformed or potentially misleading.
Writes results/cn_delays.npz (a fixed-size quantile grid of delays in minutes, which is the
sampling pool used downstream) and results/cn_delays.json (summary statistics).
"""
import json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw", "communitynotes")
RES = os.path.join(HERE, "..", "results")
TW_EPOCH = 1288834974657


def main():
    notes = pd.read_csv(os.path.join(RAW, "notes-00000.zip"), sep="\t",
                        usecols=["noteId", "tweetId", "classification", "createdAtMillis"],
                        dtype={"noteId": "int64", "tweetId": "int64", "classification": "string", "createdAtMillis": "int64"})
    hist = pd.read_csv(os.path.join(RAW, "noteStatusHistory-00000.zip"), sep="\t",
                       usecols=["noteId", "timestampMillisOfFirstNonNMRStatus", "firstNonNMRStatus"],
                       dtype={"noteId": "int64", "firstNonNMRStatus": "string"})
    summ = {"notes_total": int(len(notes)), "status_rows": int(len(hist))}
    h = hist[(hist.firstNonNMRStatus == "CURRENTLY_RATED_HELPFUL") & hist.timestampMillisOfFirstNonNMRStatus.notna()]
    m = notes[notes.classification == "MISINFORMED_OR_POTENTIALLY_MISLEADING"].merge(h, on="noteId")
    summ["notes_misleading_first_status_helpful"] = int(len(m))
    m["post_ms"] = (m.tweetId.values >> 22) + TW_EPOCH
    m["delay_min"] = (m.timestampMillisOfFirstNonNMRStatus - m.post_ms) / 60000.0
    m = m[m.tweetId > (1 << 40)]  # snowflake IDs only
    per_post = m.groupby("tweetId").agg(delay_min=("delay_min", "min"), post_ms=("post_ms", "first")).reset_index()
    per_post = per_post[per_post.delay_min > 0]
    yr = pd.to_datetime(per_post.post_ms, unit="ms").dt.year
    d = per_post.delay_min.values
    summ.update(posts_with_helpful_note=int(len(d)), delay_hours_mean=float(d.mean() / 60),
                delay_hours_quantiles={str(q): float(np.quantile(d, q) / 60) for q in [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]},
                share_within_hours={str(hh): float((d <= hh * 60).mean()) for hh in [1, 2, 4, 5.75, 8, 24, 48]},
                median_hours_by_post_year={str(int(y)): float(np.median(d[yr.values == y]) / 60) for y in sorted(yr.unique())},
                posts_by_post_year={str(int(y)): int((yr.values == y).sum()) for y in sorted(yr.unique())},
                first_post=str(pd.to_datetime(per_post.post_ms.min(), unit="ms")), last_post=str(pd.to_datetime(per_post.post_ms.max(), unit="ms")))
    pool = np.quantile(d, (np.arange(20000) + 0.5) / 20000)
    np.savez_compressed(os.path.join(RES, "cn_delays.npz"), delay_min=pool)
    json.dump(summ, open(os.path.join(RES, "cn_delays.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
