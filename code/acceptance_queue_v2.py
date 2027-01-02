"""Immutable, hash-bound A5 queue audit. Never writes legacy outputs or manuscript.

The inherited queue fit is intentionally retained here to isolate credit-bin/path
changes. This is distinct from the embargoed A2/A3 temporal estimator study.
"""
import os
for _key, _value in {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}.items():
    os.environ.setdefault(_key, _value)
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import scipy
import sklearn
import x_queue as legacy
from x_experiment import Panel, NB
from core import CFG, PROC

HERE = Path(__file__).resolve().parent
ART = HERE.parent
ROOT = ART.parents[2]
OUT = ART / "results/acceptance-v2/queue"
WORK = ART / "work/acceptance-v2/queue"
SHAPES = ("corrected", "front_loaded", "back_loaded")
SHAPE_CELLS = (("const", .10, 0.), ("const", .15, 7.))
SHAPE_POLICIES = ("pred_remaining", "velocity", "pred_virality_pois_minus_N", "hoarc", "greedy_oracle")
TOLERANCE = {"static_week_rtol": 1e-10, "static_week_atol": 1e-5,
             "learned_total_rtol": 1e-3, "learned_week_rtol": 1e-2, "learned_week_atol": 1e-4}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    """Exclusive creation; results are never overwritten, including during resume."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def log(event, **kwargs):
    obj = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": event, **kwargs}
    print(json.dumps(obj, allow_nan=False), flush=True)
    with (WORK / "execution.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, allow_nan=False) + "\n")


def binding():
    paths = [Path(PROC)/"x_panel.npz", ART/"results/rerun-20261011/x_noted_cf_rerun.npz",
             ART/"results/rerun-20261011/x_queue_raw.json", ART/"results/rerun-20261011/x_queue.json",
             HERE/"acceptance_queue_v2.py", HERE/"test_acceptance_queue_v2.py", HERE/"x_queue.py",
             HERE/"x_queue_cn.py", HERE/"x_experiment.py", HERE/"core.py", HERE/"config.json",
             ROOT/"ACCEPTANCE-PLAN-v2.md", ROOT/"revision-work/V2-NEXT-EXPERIMENT-PROTOCOL.md",
             ROOT/"revision-work/V2-SCALE-COMPARISON.md"]
    return {"files": {str(p.relative_to(ROOT)): sha(p) for p in paths},
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                            "threads": {k: os.environ[k] for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}},
            "seeds": legacy.SEEDS, "tolerance_predeclared": TOLERANCE,
            "inference_scope": "conditional paired calendar-week sensitivity; not a causal or full-pipeline CI"}


def ensure_binding():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    b = binding()
    path = WORK/"cache_binding.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != b:
            raise RuntimeError("Cache source/input/environment binding changed; preserve this run and use a new namespace")
    else:
        write_json(path, b)
        write_json(OUT/"run_manifest.json", b)
    return b


def warp_paths(cum, kdisp, shape):
    """F(sqrt(u)) / F(u^2) on the suffix, preserving every observed prefix."""
    if shape not in SHAPES:
        raise ValueError(shape)
    out = cum.copy()
    changed = np.where(kdisp < NB)[0]
    for i in changed:
        k = int(kdisp[i])
        suffix = cum[i, k:]
        u = np.linspace(0., 1., len(suffix))
        q = np.sqrt(u) if shape == "front_loaded" else u*u if shape == "back_loaded" else u
        out[i, k:] = np.interp(q, u, suffix)
        if not np.array_equal(out[i, :k+1], cum[i, :k+1]):
            raise AssertionError("Observed prefix changed")
    if not np.isfinite(out).all() or np.min(out) < -1e-8 or np.min(np.diff(out, axis=1)) < -1e-8:
        raise AssertionError("Invalid cumulative path")
    if not np.array_equal(out[:, -1], cum[:, -1]):
        raise AssertionError("Endpoint changed")
    untouched = kdisp >= NB
    if not np.array_equal(out[untouched], cum[untouched]):
        raise AssertionError("Untreated/unreplaced path changed")
    return out, changed


def exact_greedy(cum, rho, created, T0, lag):
    V = cum[:, NB]
    def score(idx, kk, e):
        age = (T0 + (e + 1) * legacy.EPOCH - created[idx]) / legacy.EPOCH
        credit_bin = np.minimum(np.ceil(age).astype(int) + lag, NB)
        return rho[idx] * (V[idx] - cum[idx, credit_bin])
    return score


def scores_for(cum, tabs, rho, created, arr_t, T0, fol, beta, gamma, lag, seed, aligned):
    V = cum[:, NB]
    stat_rand = np.random.default_rng(seed).random(len(cum))
    def stale(idx, kk, e):
        age_flag = (T0+(e+1)*legacy.EPOCH-arr_t[idx])/3600.
        return np.where(age_flag <= legacy.STALE_H, -arr_t[idx], -1e18)
    d = {"random": lambda i,k,e: stat_rand[i], "fifo": lambda i,k,e: -arr_t[i], "fifo_stale": stale,
         "newest_flag": lambda i,k,e: arr_t[i], "followers": lambda i,k,e: fol[i],
         "size_so_far": lambda i,k,e: cum[i,k], "pred_virality": lambda i,k,e: tabs["pV"][i,k],
         "pred_virality_pois_minus_N": lambda i,k,e: tabs["pVp"][i,k]-cum[i,k],
         "velocity": lambda i,k,e: tabs["vel"][i,k], "hawkes": lambda i,k,e: tabs["hawkes"][beta][i,k],
         "hoarc": lambda i,k,e: tabs["last"][i,k]+np.expm1(tabs[f"g{gamma}"][i,k]),
         "pred_remaining": lambda i,k,e: tabs["pR"][i,k],
         "pred_remaining_x_rho": lambda i,k,e: np.expm1(tabs["pR"][i,k])*rho[i],
         "greedy_oracle": exact_greedy(cum,rho,created,T0,lag) if aligned else
             lambda i,k,e: rho[i]*(V[i]-cum[i,np.minimum(np.minimum(k,NB)+1+lag,NB)])}
    return d


def flatten_tabs(tabs):
    return {**{k:v for k,v in tabs.items() if k != "hawkes"},
            **{f"hawkes_{b}":v for b,v in tabs["hawkes"].items()}}


def unflatten_tabs(flat):
    return {**{k:v for k,v in flat.items() if not k.startswith("hawkes_")},
            "hawkes": {float(k.split("_",1)[1]):v for k,v in flat.items() if k.startswith("hawkes_")}}


def cache_tabs(cum, fol, ver, models, gm, beta, seed, shape, changed=None, base=None):
    path = WORK/f"scores_seed{seed}_{shape}.npz"
    if path.exists():
        with np.load(path) as z:
            return unflatten_tabs(dict(z))
    t = time.perf_counter()
    if changed is None:
        tabs = legacy.score_tables(cum, np.log1p(fol), ver, models, gm, [beta])
    else:
        small = legacy.score_tables(cum[changed], np.log1p(fol[changed]), ver[changed], models, gm, [beta])
        tabs = unflatten_tabs({k:v.copy() for k,v in flatten_tabs(base).items()})
        for k,v in flatten_tabs(tabs).items():
            v[changed] = flatten_tabs(small)[k]
    with path.open("xb") as f:
        np.savez(f, **flatten_tabs(tabs))
    log("scores_computed", seed=seed, shape=shape, changed_histories=len(cum) if changed is None else len(changed), seconds=time.perf_counter()-t)
    return tabs


def fit_models(P, rows, seed, gamma):
    path = WORK/f"models_seed{seed}.joblib"
    if path.exists():
        obj = joblib.load(path)
        return obj["models"], obj["gamma_models"]
    t = time.perf_counter()
    X,N,V,R = legacy.training_rows(P, rows, np.random.default_rng(CFG["seed"]+seed))
    models = {"V": legacy.learner(seed).fit(X,np.log1p(V)), "R": legacy.learner(seed).fit(X,np.log1p(R)),
              "Vp": legacy.learner(seed,"poisson").fit(X,V)}
    gm = {gamma: legacy.learner(seed).fit(X,np.log1p(np.minimum(R,gamma)))}
    with path.open("xb") as f:
        joblib.dump({"models": models, "gamma_models": gm},f)
    log("models_fitted", seed=seed, seconds=time.perf_counter()-t, training_posts=len(rows))
    return models,gm


def tune(P,z,cf,U,created,rhos):
    path = OUT/"tuning.json"
    if path.exists():
        return json.loads(path.read_text())
    t=time.perf_counter()
    tr=np.where(U & (created < legacy.VAL_START))[0]
    X,N,V,R=legacy.training_rows(P,tr,np.random.default_rng(CFG["seed"]))
    models={"V":legacy.learner(0).fit(X,np.log1p(V)), "R":legacy.learner(0).fit(X,np.log1p(R)),
            "Vp":legacy.learner(0,"poisson").fit(X,V)}
    gm={g:legacy.learner(0).fit(X,np.log1p(np.minimum(R,g))) for g in legacy.GAMMAS}
    rows,cum,*_=legacy.build_population(P,z,cf,legacy.VAL_START,legacy.SPLIT)
    keep=P.group[rows]=="untreated";rows,cum=rows[keep],cum[keep]
    def extra(tabs,cum,rho):
        d={f"hoarc_{g}":(lambda g:lambda i,k,e:tabs["last"][i,k]+np.expm1(tabs[f"g{g}"][i,k]))(g) for g in legacy.GAMMAS}
        d.update({f"hawkes_{b}":(lambda b:lambda i,k,e:tabs["hawkes"][b][i,k])(b) for b in legacy.BETAS})
        return d
    runs,_,_=legacy.run_queue(P,z,rows,cum,models,gm,legacy.BETAS,rhos,[("const",.1,0.)],0,extra)
    vv=runs[("const",.1,0.)];orc=vv["greedy_oracle"][0].sum()
    result={"gamma_values":{str(g):float(vv[f"hoarc_{g}"][0].sum()/orc) for g in legacy.GAMMAS},
            "beta_values":{str(b):float(vv[f"hawkes_{b}"][0].sum()/orc) for b in legacy.BETAS},
            "gamma":max(legacy.GAMMAS,key=lambda g:vv[f"hoarc_{g}"][0].sum()),
            "beta":max(legacy.BETAS,key=lambda b:vv[f"hawkes_{b}"][0].sum()), "n_validation_posts":len(rows)}
    write_json(path,result);log("tuning_completed",seconds=time.perf_counter()-t,**result)
    return result


def replay(P,z,rows,cum,kdisp,treated,tabs,rhos,configs,seed,gamma,beta,shape,mode,policies=None):
    created=z["created_s"].astype(np.int64)[rows];fol=z["followers"].astype(float)[rows]
    arr_t=created+P.flag_h[rows]*3600.;T0=int(np.floor(arr_t.min()/legacy.EPOCH)*legacy.EPOCH)
    arr_epoch=np.floor((arr_t-T0)/legacy.EPOCH).astype(int)
    n_epochs=int(np.ceil((created.max()+36*3600-T0)/legacy.EPOCH))+1
    wk=legacy.week_of(n_epochs)
    month=((T0+(np.arange(n_epochs)+1)*legacy.EPOCH).astype("datetime64[s]").astype("datetime64[M]").astype(str))
    month_labels,month_idx=np.unique(month,return_inverse=True)
    V=cum[:,-1];flag_bin=np.ceil(P.flag_h[rows]*4).astype(int)
    total_after_flag=float((V-cum[np.arange(len(rows)),np.minimum(flag_bin,NB)]).sum())
    result=[]
    for variant,cap,lag_h in configs:
        name=f"{shape}_{mode}_s{seed}_{variant}_c{cap:g}_l{lag_h:g}.json"
        path=OUT/"checkpoints"/name
        if path.exists():
            result.append(json.loads(path.read_text()));continue
        rho=rhos[variant](fol);lag=int(round(lag_h*4))
        val=lambda i,k:rho[i]*(V[i]-cum[i,np.minimum(k,NB)])
        scores=scores_for(cum,tabs,rho,created,arr_t,T0,fol,beta,gamma,lag,seed,mode=="aligned")
        selected=policies or legacy.POLICIES
        weekly={};monthly={};ages={}; timings={}
        for pol in selected:
            if policies is None and seed != 0 and pol in legacy.STATIC:
                continue
            t=time.perf_counter()
            per,age=legacy.simulate(scores[pol],val,arr_epoch,created,n_epochs,T0,cap*len(rows),lag,CFG["seed"]+7)
            weekly[pol]=np.bincount(wk,weights=per,minlength=wk.max()+1).tolist()
            monthly[pol]=dict(zip(month_labels,np.bincount(month_idx,weights=per).tolist()))
            ages[pol]=float(age);timings[pol]=time.perf_counter()-t
        # Observed-note timing is the inherited k_display+1 convention, explicitly distinct
        # from dispatch credit ceil(age)+lag. Keep it identical in every mode.
        real_epoch=np.floor((created+np.minimum(kdisp,NB)*legacy.EPOCH-T0)/legacy.EPOCH).astype(int)
        ok=treated & (kdisp<NB) & (real_epoch>=0) & (real_epoch<n_epochs)
        rv=rho*(V-cum[np.arange(len(rows)),np.minimum(kdisp+1,NB)])
        weekly["community_notes_observed"]=np.bincount(wk[real_epoch[ok]],weights=rv[ok],minlength=wk.max()+1).tolist()
        monthly["community_notes_observed"]=dict(zip(month_labels,np.bincount(month_idx[real_epoch[ok]],weights=rv[ok],minlength=len(month_labels)).tolist()))
        rec={"shape":shape,"credit_mode":mode,"seed":seed,"variant":variant,"capacity":cap,"lag_h":lag_h,
             "weekly":weekly,"monthly":monthly,"mean_age_served_h":ages,"total_after_flag":total_after_flag,
             "policy_seconds":timings,"n_epochs":n_epochs,"T0":T0}
        write_json(path,rec);result.append(rec)
        log("cell_completed",shape=shape,credit_mode=mode,seed=seed,variant=variant,capacity=cap,lag_h=lag_h,seconds=sum(timings.values()))
    return result


def check_reproduction(runs,arch,tuning):
    checks=[]
    for r in runs:
        old=next(a for a in arch["runs"] if (a["seed"],a["variant"],a["capacity"],a["lag_h"])==(r["seed"],r["variant"],r["capacity"],r["lag_h"]))
        for p,w in r["weekly"].items():
            if p not in old["weekly"]:continue
            a=np.array(w);b=np.array(old["weekly"][p]);static=p in legacy.STATIC or p=="community_notes_observed"
            total_err=float(abs(a.sum()-b.sum())/max(abs(b.sum()),1.))
            ok=bool(np.allclose(a,b,rtol=TOLERANCE["static_week_rtol"] if static else TOLERANCE["learned_week_rtol"],
                                atol=TOLERANCE["static_week_atol"] if static else TOLERANCE["learned_week_atol"]))
            if not static:ok=ok and total_err<=TOLERANCE["learned_total_rtol"]
            checks.append({"seed":r["seed"],"variant":r["variant"],"capacity":r["capacity"],"lag_h":r["lag_h"],"policy":p,
                           "passed":ok,"relative_total_error":total_err,"max_absolute_week_error":float(np.max(abs(a-b)))})
    tuning_ok=tuning["gamma"]==arch["info"]["tuning"]["gamma"] and tuning["beta"]==arch["info"]["tuning"]["beta"]
    return {"passed":tuning_ok and all(c["passed"] for c in checks),"tuning_choice_passed":tuning_ok,
            "tolerance":TOLERANCE,"checks":checks,"n_failed":sum(not c["passed"] for c in checks)}


def aggregate(runs):
    rng=np.random.default_rng(CFG["seed"]);cells=[]
    keys=sorted({(r["shape"],r["credit_mode"],r["variant"],r["capacity"],r["lag_h"]) for r in runs})
    for key in keys:
        rr=[r for r in runs if (r["shape"],r["credit_mode"],r["variant"],r["capacity"],r["lag_h"])==key]
        pols={p:np.mean([r["weekly"][p] for r in rr if p in r["weekly"]],axis=0) for p in rr[0]["weekly"]}
        W=len(pols["greedy_oracle"]);boots=rng.integers(0,W,(1000,W));orc=pols["greedy_oracle"]
        den=orc[boots].sum(1);bad=int(np.sum(~np.isfinite(den)|(den<=0)))
        cell=dict(zip(("shape","credit_mode","variant","capacity","lag_h"),key));cell.update(n_model_seeds=len(rr),n_weeks=W,invalid_denominator_draws=bad,rules={},paired={},monthly={})
        for p,w in pols.items():
            vals=w[boots].sum(1)/den if bad==0 else None
            cell["rules"][p]={"vs_greedy":float(w.sum()/orc.sum()),"total_value":float(w.sum()),
                "averted_share_after_flag":float(w.sum()/rr[0]["total_after_flag"]),
                "conditional_week_range":np.percentile(vals,[2.5,97.5]).tolist() if vals is not None else None,
                "model_seed_totals":{str(r["seed"]):float(np.sum(r["weekly"][p])) for r in rr if p in r["weekly"]}}
            labels=rr[0]["monthly"][p]
            cell["monthly"][p]={m:float(np.mean([r["monthly"][p][m] for r in rr if p in r["monthly"]])) for m in labels}
        for p in ("velocity","pred_virality_pois_minus_N","hoarc","pred_virality","community_notes_observed"):
            if p not in pols:continue
            delta=pols["pred_remaining"]-pols[p]
            draws=delta[boots].sum(1)/den if bad==0 else None
            cell["paired"]["pred_remaining-"+p]={"fraction_of_greedy":float(delta.sum()/orc.sum()),"absolute_total":float(delta.sum()),
                 "conditional_week_range":np.percentile(draws,[2.5,97.5]).tolist() if draws is not None else None,
                 "monthly_absolute":{m:cell["monthly"]["pred_remaining"][m]-cell["monthly"][p][m] for m in cell["monthly"][p]}}
        cells.append(cell)
    return {"scope":"conditional shared-week sensitivity with fixed learned fits; finite replay, not causal inference", "cells":cells}


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--run",action="store_true");args=parser.parse_args()
    if not args.run:parser.error("Explicit --run required")
    ensure_binding();t0=time.perf_counter();log("start")
    P=Panel();z=np.load(Path(PROC)/"x_panel.npz");P.flag_h=z["flag_h"]
    cf=dict(np.load(ART/"results/rerun-20261011/x_noted_cf_rerun.npz"))
    created=z["created_s"].astype(np.int64);U=(P.group=="untreated")&np.isfinite(P.flag_h)&(P.flag_h<36)
    med_fol=float(np.median(z["followers"][U]));rhos={"const":lambda f:np.full(len(f),legacy.RHO_CONST),
        "followers_published":lambda f:np.where(f<=med_fol,*legacy.RHO_FOL),
        "followers_stress":lambda f:.60-.50*(np.argsort(np.argsort(f))+.5)/len(f)}
    archived=json.loads((ART/"results/rerun-20261011/x_queue_raw.json").read_text())
    configs=[(r["variant"],r["capacity"],r["lag_h"]) for r in archived["runs"] if r["seed"]==0]
    tuning=tune(P,z,cf,U,created,rhos);gamma,beta=tuning["gamma"],tuning["beta"]
    rows,cum,kdisp,treated,n_rep,n_drop=legacy.build_population(P,z,cf,legacy.SPLIT,created.max()+1)
    tr=np.where(U&(created<legacy.SPLIT))[0];fol=z["followers"].astype(float)[rows];ver=z["verified"].astype(float)[rows]
    metadata={"n_queue_posts":len(rows),"n_train_posts":len(tr),"n_noted_in_queue":int(treated.sum()),"n_replaced":n_rep,"n_drop":n_drop,
        "row_ids_sha256":hashlib.sha256(z["ids"][rows].tobytes()).hexdigest(),"n_full_grid_cells":len(configs),
        "exact_epoch_boundary_posts":int(np.sum(created[rows]%legacy.EPOCH==0)),"training_design":"original pre-Jan2024 creation cutoff; intentional inherited benchmark fit, not outcome-embargo temporal evaluation",
        "static_seed_convention":"full legacy grid static policies seed0 only; aligned greedy copied across 3 seeds because it has no model; shape policies all3seeds",
        "observed_note_credit":"inherited k_display+1; distinct from dispatch ceil(age)+lag"}
    if len(rows)!=archived["info"]["n_queue_posts"] or len(configs)!=20:raise AssertionError("Population/grid changed")
    if not (OUT/"population.json").exists():write_json(OUT/"population.json",metadata)
    base_runs=[];all_runs=[]
    for seed in legacy.SEEDS:
        models,gm=fit_models(P,tr,seed,gamma)
        tabs=cache_tabs(cum,fol,ver,models,gm,beta,seed,"corrected")
        runs=replay(P,z,rows,cum,kdisp,treated,tabs,rhos,configs,seed,gamma,beta,"corrected","legacy")
        base_runs.extend(runs);all_runs.extend(runs)
        exact=replay(P,z,rows,cum,kdisp,treated,tabs,rhos,configs,seed,gamma,beta,"corrected","aligned",("greedy_oracle",))
        # The alignment change affects only greedy scoring. Identity-reuse unchanged rules
        # is exact, not an approximation; observed note timing also stays fixed.
        for old,new in zip(runs,exact):
            merged={**old,"credit_mode":"aligned","weekly":{**old["weekly"],**new["weekly"]},
                    "monthly":{**old["monthly"],**new["monthly"]},
                    "mean_age_served_h":{**old["mean_age_served_h"],**new["mean_age_served_h"]},
                    "unchanged_policy_identity_reuse":True}
            all_runs.append(merged)
        for shape in SHAPES:
            shaped,changed=warp_paths(cum,kdisp,shape)
            stabs=tabs if shape=="corrected" else cache_tabs(shaped,fol,ver,models,gm,beta,seed,shape,changed,tabs)
            shape_runs=replay(P,z,rows,shaped,kdisp,treated,stabs,rhos,SHAPE_CELLS,seed,gamma,beta,shape,"shape_aligned",SHAPE_POLICIES)
            all_runs.extend(shape_runs)
            del stabs,shaped
        del tabs,models,gm
    reproduction=check_reproduction(base_runs,archived,tuning)
    if not (OUT/"reproduction.json").exists():write_json(OUT/"reproduction.json",reproduction)
    result=aggregate(all_runs);result["baseline_reproduction_passed"]=reproduction["passed"]
    result["promotable"]=reproduction["passed"];result["wall_seconds_this_invocation"]=time.perf_counter()-t0
    if not (OUT/"summary.json").exists():write_json(OUT/"summary.json",result)
    log("complete",seconds=time.perf_counter()-t0,reproduction_passed=reproduction["passed"],failed_checks=reproduction["n_failed"],cells=len(result["cells"]))


if __name__=="__main__":main()
