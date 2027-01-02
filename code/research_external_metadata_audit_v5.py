"""Read every column of the one complete public metadata member; aggregate checks only."""
import json,hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'artifact/work/research-v5/external/selected/data/tweet_metadata.parquet'
OUT=ROOT/'artifact/results/research-v5/external/metadata-audit.json'
def main():
    if OUT.exists():raise RuntimeError('Preserve previous metadata audit')
    table=pq.read_table(P);columns=[]
    for name in table.column_names:
        col=table[name];columns.append({'name':name,'type':str(col.type),'rows':len(col),'nulls':col.null_count})
    ids=table['tweet_id'].to_pandas().astype(str);panel=np.load(ROOT/'artifact/data/processed/x_panel.npz')['ids'].astype(str)
    result={'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'member_sha256':hashlib.sha256(P.read_bytes()).hexdigest(),
      'rows':table.num_rows,'all_columns_read':len(columns),'columns':columns,'unique_source_tweet_ids':int(ids.nunique()),'duplicate_tweet_ids':int(ids.duplicated().sum()),
      'exact_normalized_string_ID_matches_to_current_panel':int(np.isin(ids.to_numpy(),panel).sum()),
      'join_scope':'Exact string check only. Anonymous source IDs do not provide cross-source alignment; zero matches cannot establish independent underlying posts.',
      'prefix_trajectory_available_in_acquired_members':False,'complete_cached_treatment_effects_available':False,'external_numerical_replication_completed':False,
      'partial_files_not_read_as_valid_parquet':[p.name for p in P.parents[2].glob('*.incomplete')]}
    OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print('METADATA AUDIT',result['rows'],len(columns),result['unique_source_tweet_ids'],result['exact_normalized_string_ID_matches_to_current_panel'])
if __name__=='__main__':main()
