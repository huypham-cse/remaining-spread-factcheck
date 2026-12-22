"""Parse the Weibo rumour threads (Ma et al., IJCAI 2016) into per-cascade event-time arrays.

Reads the zip directly. For each event the first post is the source; every other post is a
repost with a Unix timestamp "t". Output mirrors prep_twitter.py (delays in minutes).
Label 1 = rumour (collected from the Sina community management centre), 0 = non-rumour.
"""
import json, os, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(HERE, "..", "data", "raw", "rumdect_weibo.zip")
OUT = os.path.join(HERE, "..", "data", "processed")


def main():
    z = zipfile.ZipFile(ZIP)
    labels = {}
    for line in z.read("Weibo.txt").decode().splitlines():
        p = line.split("\t")
        labels[p[0].split(":")[1]] = int(p[1].split(":")[1])
    ids, labs, arrs, direct = [], [], [], []
    stats = {"negative_delay_events_dropped": 0, "events_missing": 0, "duplicate_user_events_dropped": 0}
    for k, eid in enumerate(sorted(labels)):
        try:
            posts = json.loads(z.read(f"Weibo/{eid}.json"))
        except KeyError:
            stats["events_missing"] += 1
            continue
        src = posts[0]
        t0 = src["t"]
        seen, rows = {src.get("uid")}, []
        for p in sorted(posts[1:], key=lambda q: q["t"]):  # one event per user, the earliest
            if p.get("uid") in seen:
                stats["duplicate_user_events_dropped"] += 1
                continue
            seen.add(p.get("uid")); rows.append(p)
        ts = np.array([p["t"] - t0 for p in rows], dtype=np.float64) / 60.0
        par = np.array([p.get("parent") == src.get("mid") for p in rows], dtype=bool)
        stats["negative_delay_events_dropped"] += int((ts < 0).sum())
        keep = ts >= 0
        direct.append(float(par[keep].mean()) if keep.sum() else 0.0)  # share of direct reposts of the source
        ids.append(eid); labs.append("false" if labels[eid] == 1 else "non-rumor")
        arrs.append(np.sort(ts[keep]))
    lens = np.array([len(a) for a in arrs])
    np.savez_compressed(os.path.join(OUT, "weibo.npz"), ids=np.array(ids), labels=np.array(labs),
                        source=np.array(["weibo"] * len(ids)), offsets=np.concatenate([[0], np.cumsum(lens)]),
                        times_min=np.concatenate(arrs), direct_share=np.array(direct))
    stats.update(unique_cascades=len(ids), events=int(lens.sum()),
                 label_counts={l: int(sum(x == l for x in labs)) for l in ["false", "non-rumor"]},
                 mean_share_of_events_attached_to_root=float(np.mean(direct)))
    json.dump(stats, open(os.path.join(HERE, "..", "results", "prep_weibo_stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
