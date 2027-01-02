"""A5 r2: repair shape-mode greedy dispatch without refitting any learned score.

The frozen v2 shape runs used legacy greedy because mode=='aligned' omitted
'shape_aligned'. Preserve them; recompute greedy only, with explicit provenance.
"""
import os
os.environ["OMP_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import json,time
from pathlib import Path
import numpy as np
import acceptance_queue_v2 as q

OUT=q.ART/"results/acceptance-v2/queue-r2"
MODES={"legacy":False,"aligned":True,"shape_aligned":True}


def greedy_for_mode(mode,cum,rho,created,T0,lag):
    aligned=MODES[mode]
    if aligned:return q.exact_greedy(cum,rho,created,T0,lag)
    V=cum[:,-1]
    return lambda i,k,e:rho[i]*(V[i]-cum[i,np.minimum(np.minimum(k,q.NB)+1+lag,q.NB)])


def shape_comparisons(runs):
    rng=np.random.default_rng(q.CFG["seed"]+2026);out=[]
    for _,cap,lag in q.SHAPE_CELLS:
        cells={s:[r for r in runs if r["shape"]==s and r["capacity"]==cap and r["lag_h"]==lag] for s in q.SHAPES}
        means={s:{p:np.mean([r["weekly"][p] for r in rr],axis=0) for p in rr[0]["weekly"]} for s,rr in cells.items()}
        W=len(means["corrected"]["greedy_oracle"]);boots=rng.integers(0,W,(1000,W))
        for s in ("front_loaded","back_loaded"):
            for p in ("velocity","pred_virality_pois_minus_N","hoarc"):
                a,b=means[s],means["corrected"]
                da=a["pred_remaining"]-a[p];db=b["pred_remaining"]-b[p]
                xa=a["greedy_oracle"][boots].sum(1);xb=b["greedy_oracle"][boots].sum(1)
                bad=int(np.sum((xa<=0)|(xb<=0)|~np.isfinite(xa)|~np.isfinite(xb)))
                draws=da[boots].sum(1)/xa-db[boots].sum(1)/xb if bad==0 else None
                out.append({"shape":s,"reference_shape":"corrected","capacity":cap,"lag_h":lag,"contrast":"pred_remaining-"+p,
                    "change_in_fraction_of_shape_specific_greedy":float(da.sum()/a["greedy_oracle"].sum()-db.sum()/b["greedy_oracle"].sum()),
                    "paired_shared_week_range":np.percentile(draws,[2.5,97.5]).tolist() if draws is not None else None,
                    "invalid_denominator_draws":bad,"change_in_absolute_gap":float(da.sum()-db.sum())})
    return out


def main():
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"summary.json").exists():raise FileExistsError("r2 completed outputs already exist")
    original_files=[p for p in q.OUT.rglob("*") if p.is_file()]
    sources=[Path(__file__),q.HERE/"test_acceptance_queue_shape_fix_v2.py",q.HERE/"acceptance_queue_v2.py",
             q.WORK/"cache_binding.json",Path(q.PROC)/"x_panel.npz",q.ART/"results/rerun-20261011/x_noted_cf_rerun.npz"]
    score_files=sorted(q.WORK.glob("scores_seed*.npz"))
    q.write_json(OUT/"run_manifest.json",{"revision":"A5 shape greedy routing correction r2","source_and_inputs":{str(p.relative_to(q.ROOT)):q.sha(p) for p in sources},
        "prior_outputs":{str(p.relative_to(q.ROOT)):q.sha(p) for p in original_files},
        "private_original_score_cache_sha256":{str(p.relative_to(q.ROOT)):q.sha(p) for p in score_files},
        "operation":"18 fresh credited-ceil greedy replays; all learned/static non-greedy outcomes reused by exact identity with source hashes; no fitting",
        "supersedes":"Only prior queue shape greedy values and all derived greedy-normalized summaries/ranges; original prior artifacts remain preserved",
        "gate":"Original 50/500 archive reproduction failures remain; no waiver"})
    P=q.Panel();z=np.load(Path(q.PROC)/"x_panel.npz");P.flag_h=z["flag_h"]
    cf=dict(np.load(q.ART/"results/rerun-20261011/x_noted_cf_rerun.npz"))
    created_all=z["created_s"].astype(np.int64)
    rows,cum,kdisp,treated,*_=q.legacy.build_population(P,z,cf,q.legacy.SPLIT,created_all.max()+1)
    created=created_all[rows];arr_t=created+P.flag_h[rows]*3600.
    T0=int(np.floor(arr_t.min()/900)*900);arr_epoch=np.floor((arr_t-T0)/900).astype(int)
    ne=int(np.ceil((created.max()+36*3600-T0)/900))+1;wk=q.legacy.week_of(ne)
    months=(T0+(np.arange(ne)+1)*900).astype("datetime64[s]").astype("datetime64[M]").astype(str)
    labels,mi=np.unique(months,return_inverse=True)
    newshape=[]
    for shape in q.SHAPES:
        shaped,_=q.warp_paths(cum,kdisp,shape);V=shaped[:,-1];rho=np.full(len(rows),.461)
        for _,cap,lag_h in q.SHAPE_CELLS:
            lag=int(round(lag_h*4));score=greedy_for_mode("shape_aligned",shaped,rho,created,T0,lag)
            value=lambda i,k:rho[i]*(V[i]-shaped[i,np.minimum(k,q.NB)])
            for seed in q.legacy.SEEDS:
                name=f"{shape}_shape_aligned_s{seed}_const_c{cap:g}_l{lag_h:g}.json"
                oldpath=q.OUT/"checkpoints"/name;old=json.loads(oldpath.read_text())
                t=time.perf_counter()
                per,age=q.legacy.simulate(score,value,arr_epoch,created,ne,T0,cap*len(rows),lag,q.CFG["seed"]+7)
                weekly=np.bincount(wk,weights=per,minlength=wk.max()+1).tolist()
                monthly=dict(zip(labels,np.bincount(mi,weights=per,minlength=len(labels)).tolist()))
                rec={**old,"weekly":{**old["weekly"],"greedy_oracle":weekly},
                    "monthly":{**old["monthly"],"greedy_oracle":monthly},
                    "mean_age_served_h":{**old["mean_age_served_h"],"greedy_oracle":float(age)},
                    "policy_seconds":{"greedy_oracle_r2":time.perf_counter()-t},"greedy_credit_mode":"credited_ceil_age_plus_lag",
                    "identity_reuse_source":str(oldpath.relative_to(q.ROOT)),"identity_reuse_source_sha256":q.sha(oldpath),
                    "identity_reused_policies":[p for p in old["weekly"] if p!="greedy_oracle"],
                    "old_legacy_greedy_total":float(np.sum(old["weekly"]["greedy_oracle"])),"new_aligned_greedy_total":float(np.sum(weekly))}
                q.write_json(OUT/"checkpoints"/name,rec);newshape.append(rec)
        del shaped
    allruns=[]
    for oldpath in sorted((q.OUT/"checkpoints").glob("corrected_legacy*.json")):
        old=json.loads(oldpath.read_text());allruns.append(old)
        exactpath=q.OUT/"checkpoints"/oldpath.name.replace("_legacy_","_aligned_")
        exact=json.loads(exactpath.read_text())
        allruns.append({**old,"credit_mode":"aligned","weekly":{**old["weekly"],**exact["weekly"]},
            "monthly":{**old["monthly"],**exact["monthly"]},"mean_age_served_h":{**old["mean_age_served_h"],**exact["mean_age_served_h"]}})
    allruns.extend(newshape);summary=q.aggregate(allruns)
    summary.update(revision="r2 credited-ceil greedy for all shape runs",baseline_reproduction_passed=False,promotable=False,
        inherited_archive_failed_checks=50,wall_seconds_this_invocation=time.perf_counter()-start,
        prior_bug="v2 replay dispatched mode=='aligned' only; shape_aligned incorrectly routed to legacy greedy; repaired in separate source/output namespace")
    assert len(summary["cells"])==46 and len(newshape)==18
    q.write_json(OUT/"summary.json",summary)
    q.write_json(OUT/"shape_paired_comparisons.json",{"scope":"Fixed-fitted-model scenario sensitivity; shared calendar-week resamples; no full-pipeline CI", "comparisons":shape_comparisons(newshape)})
    # Corrected shape must match independently aligned full-grid greedy at both cells.
    parity=[]
    for r in newshape:
        if r["shape"]!="corrected":continue
        name=f"corrected_aligned_s{r['seed']}_const_c{r['capacity']:g}_l{r['lag_h']:g}.json"
        old=json.loads((q.OUT/"checkpoints"/name).read_text())
        ok=bool(np.array_equal(r["weekly"]["greedy_oracle"],old["weekly"]["greedy_oracle"]))
        parity.append({"seed":r["seed"],"capacity":r["capacity"],"lag_h":r["lag_h"],"weekly_exact_match":ok})
    assert all(x["weekly_exact_match"] for x in parity)
    q.write_json(OUT/"validation.json",{"corrected_shape_vs_fullgrid_aligned_greedy":parity,"all_six_exact":True,
        "unchanged_prior_output_hashes":all(q.sha(p)==json.loads((OUT/"run_manifest.json").read_text())["prior_outputs"][str(p.relative_to(q.ROOT))] for p in original_files)})
    hashes={str(p.relative_to(q.ROOT)):q.sha(p) for p in OUT.rglob("*") if p.is_file()}
    q.write_json(OUT/"output_checksums.json",{"files":hashes})
    print(json.dumps({"seconds":time.perf_counter()-start,"cells":46,"fresh_greedy_runs":18,"all_six_corrected_shape_exact_matches":True,"promotable":False}))


if __name__=="__main__":main()
