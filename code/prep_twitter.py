"""Parse Twitter15/16 propagation trees (Ma et al., ACL 2017) into per-cascade event-time arrays.

Output: data/processed/twitter.npz with, per unique source tweet, the sorted non-negative
delays (minutes) of every non-root user (one event per user, the earliest), and the label.
Cascades that appear in both twitter15 and twitter16 are kept once.
"""
import json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "data", "raw", "rumor_detection_acl2017")
OUT = os.path.join(HERE, "..", "data", "processed")
PAT = re.compile(r"\['(.*?)', '(.*?)', '(.*?)'\]->\['(.*?)', '(.*?)', '(.*?)'\]")


def main():
    seen = {}
    stats = {"negative_delay_events_dropped": 0, "duplicate_user_events_dropped": 0, "duplicates_across_sets": 0, "per_set": {}}
    for d in ["twitter15", "twitter16"]:
        labels = {}
        for line in open(os.path.join(ROOT, d, "label.txt")):
            lab, sid = line.strip().split(":")
            labels[sid] = lab
        stats["per_set"][d] = len(labels)
        for sid, lab in labels.items():
            if sid in seen:
                stats["duplicates_across_sets"] += 1
                continue
            first = {}  # each user counted once per cascade, at their earliest event
            for line in open(os.path.join(ROOT, d, "tree", sid + ".txt")):
                m = PAT.match(line.strip())
                if m is None or m.group(1) == "ROOT":
                    continue
                t = float(m.group(6))
                if t < 0:
                    stats["negative_delay_events_dropped"] += 1
                    continue
                if m.group(4) == m.group(1) and m.group(5) == sid:
                    continue  # the root user
                is_direct = m.group(2) == sid and float(m.group(3)) == 0.0
                if m.group(4) not in first or t < first[m.group(4)][0]:
                    if m.group(4) in first:
                        stats["duplicate_user_events_dropped"] += 1
                    first[m.group(4)] = (t, is_direct)
                else:
                    stats["duplicate_user_events_dropped"] += 1
            ts = [v[0] for v in first.values()]
            direct = sum(v[1] for v in first.values())
            ts = np.sort(np.asarray(ts, dtype=np.float64))
            seen[sid] = (lab, ts, direct / max(len(ts), 1), d)
    ids = sorted(seen)
    lens = np.array([len(seen[i][1]) for i in ids])
    np.savez_compressed(
        os.path.join(OUT, "twitter.npz"),
        ids=np.array(ids),
        labels=np.array([seen[i][0] for i in ids]),
        source=np.array([seen[i][3] for i in ids]),
        offsets=np.concatenate([[0], np.cumsum(lens)]),
        times_min=np.concatenate([seen[i][1] for i in ids]),
        direct_share=np.array([seen[i][2] for i in ids]),
    )
    stats["unique_cascades"] = len(ids)
    stats["events"] = int(lens.sum())
    stats["label_counts"] = {l: int(sum(seen[i][0] == l for i in ids)) for l in ["false", "true", "unverified", "non-rumor"]}
    stats["mean_share_of_events_attached_to_root"] = float(np.mean([seen[i][2] for i in ids]))
    json.dump(stats, open(os.path.join(HERE, "..", "results", "prep_twitter_stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
