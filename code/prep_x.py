"""Build the X panel from the replication data of Chuai et al. (OSF m642d).

Input: per-post repost counts in 15-minute bins for the first 36 hours, post features, and
Community Notes with the time each note was first rated helpful (displayed).
Output data/processed/x_panel.npz:
  counts   (n_posts, 144) reposts per 15-minute bin
  group    'untreated' = at least one note classifying the post as misleading and no note
           ever rated helpful; 'treated' = a misleading-class note was displayed
  delay_h  for treated posts, hours from post creation to the first displayed note
  flag_h   hours from post creation to the first note (any status) calling the post misleading
  created_s post creation time, Unix seconds
Only posts created in the global roll-out period are kept.
"""
import json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw", "chuai_osf")
OUT = os.path.join(HERE, "..", "data", "processed")
MIS = "MISINFORMED_OR_POTENTIALLY_MISLEADING"


def main():
    t = pd.read_parquet(os.path.join(RAW, "tweet_feature_data.parquet"))
    n = pd.read_parquet(os.path.join(RAW, "note_feature_data.parquet"))
    r = pd.read_parquet(os.path.join(RAW, "retweet_ts_quarter_hour_data.parquet"))
    stats = {"posts_in_release": int(len(t)), "notes_in_release": int(len(n))}
    t = t[t.tweet_date_interval == "roll-out"].set_index("tweet_id").sort_index()
    stats["posts_rollout"] = int(len(t))
    n = n[n.tweet_id.isin(t.index)]
    shown = n.note_date_crh_first.notna() | n.note_crh_any
    any_shown = shown.groupby(n.tweet_id).any()
    has_mis = (n.note_classification == MIS).groupby(n.tweet_id).any()
    first_mis = n[(n.note_classification == MIS) & n.note_date_crh_first.notna()].groupby("tweet_id").note_date_crh_first.min()
    first_any = n[n.note_date_crh_first.notna()].groupby("tweet_id").note_date_crh_first.min()
    group = pd.Series("excluded", index=t.index)
    group[has_mis.reindex(t.index, fill_value=False) & ~any_shown.reindex(t.index, fill_value=False)] = "untreated"
    # treated: the first displayed note is a misleading-class note
    tr = first_mis.index[first_mis.values == first_any.reindex(first_mis.index).values]
    group[tr] = "treated"
    delay = (first_mis.reindex(t.index) - t.tweet_date_created).dt.total_seconds() / 3600.0
    # flag time: creation of the first note classifying the post as misleading (hours after post creation)
    first_written = n[n.note_classification == MIS].groupby("tweet_id").note_date_created.min()
    flag = (first_written.reindex(t.index) - t.tweet_date_created).dt.total_seconds() / 3600.0
    delay[group != "treated"] = np.nan
    group[(group == "treated") & ~(delay > 0)] = "excluded"
    # pivot the long series (already 144 rows per post)
    r = r[r.tweet_id.isin(t.index)].sort_values(["tweet_id", "tweet_age_hours"])
    ids = r.tweet_id.values[::144]
    assert len(r) == 144 * len(ids) and (r.tweet_age_hours.values[:144] == np.arange(1, 145) / 4).all()
    counts = r.tweet_retweet_count.values.reshape(-1, 144).astype(np.int32)
    t = t.reindex(ids); group = group.reindex(ids); delay = delay.reindex(ids); flag = flag.reindex(ids)
    keep = (group != "excluded").values
    np.savez_compressed(os.path.join(OUT, "x_panel.npz"), ids=ids[keep], counts=counts[keep],
                        group=np.array(list(group.values[keep]), dtype="U9"), delay_h=delay.values[keep],
                        followers=t.user_follower_count.values[keep], verified=t.user_is_verified.values[keep],
                        flag_h=flag.values[keep], created_s=(t.tweet_date_created.values[keep].astype("datetime64[s]").astype(np.int64)),
                        created=np.array([str(x) for x in t.tweet_date_created.values[keep].astype("datetime64[s]")], dtype="U19"))
    g, d = group.values[keep], delay.values[keep]
    V = counts[keep].sum(1)
    stats.update(posts_kept=int(keep.sum()), untreated=int((g == "untreated").sum()), treated=int((g == "treated").sum()),
                 treated_delay_hours={"mean": float(np.nanmean(d)), **{str(q): float(np.nanquantile(d, q)) for q in [0.1, 0.25, 0.5, 0.75, 0.9]}},
                 treated_share_delay_within_36h=float((d[g == "treated"] < 36).mean()),
                 treated_share_delay_within_5p75h=float((d[g == "treated"] < 5.75).mean()),
                 reposts36h_quantiles={k: {str(q): float(np.quantile(V[g == k], q)) for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]} for k in ["untreated", "treated"]},
                 first_post=str(t.tweet_date_created[keep].min()), last_post=str(t.tweet_date_created[keep].max()))
    cum = counts[keep][g == "untreated"].sum(0).cumsum()
    stats["untreated_pooled_half_life_36h_hours"] = float((np.searchsorted(cum, cum[-1] / 2) + 1) / 4)
    json.dump(stats, open(os.path.join(HERE, "..", "results", "prep_x_stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
