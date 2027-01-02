"""Exploratory temporal evaluator audit. Writes only acceptance-v2 outputs/caches.

Frozen models/matches/selections conditional ranges are NOT population confidence intervals.
See revision-work/V2-NEXT-EXPERIMENT-PROTOCOL.md and execution amendment.
"""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import argparse
import hashlib
import json
import pickle
import platform
import time
from pathlib import Path
import numpy as np
import scipy
import sklearn
from sklearn.linear_model import Ridge
from core import PROC
from x_experiment import Panel
from x_queue import learner, _ts
from x_effects import match_features
from revision_joint import block_contributions, range_summary, slope_summary as legacy_slope_summary

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parents[1]
OUT = ROOT / 'artifact/results/acceptance-v2/effects'
WORK = ROOT / 'artifact/work/acceptance-v2/effects-r3'
PROTOCOL = WORKSPACE / 'revision-work/V2-NEXT-EXPERIMENT-PROTOCOL.md'
AMENDMENT = WORKSPACE / 'revision-work/A2-A3-EXECUTION.md'
NAMES = ('log_gbm', 'linear', 'poisson')
SEEDS = (20261106, 20261111, 20261112, 20261113, 20261114, 20261115)

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()

def ids_hash(ids):
    return hashlib.sha256(('\n'.join(map(str, ids)) + '\n').encode()).hexdigest()

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    invalid=[]
    def clean(value, key=''):
        if isinstance(value,dict): return {k:clean(v,key+'/'+str(k)) for k,v in value.items()}
        if isinstance(value,(list,tuple)): return [clean(v,key+'/'+str(i)) for i,v in enumerate(value)]
        if isinstance(value,(float,np.floating)) and not np.isfinite(value): invalid.append(key);return None
        return value
    safe=clean(obj)
    if invalid and isinstance(safe,dict): safe['_nonfinite_serialization']={'status':'unsupported_nonfinite_fields','count':len(invalid),'paths':invalid}
    temp.write_text(json.dumps(safe, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)

def slope_summary(num_point, den_point, num_draws, den_draws, counts):
    point,draws,valid=legacy_slope_summary(num_point,den_point,num_draws,den_draws,counts)
    if not np.all(np.isfinite(num_point[:5])) or not np.all(np.isfinite(den_point[:5])): point=None
    valid &= np.all(np.isfinite(num_draws[:,:5])&np.isfinite(den_draws[:,:5]),axis=1)
    return point,draws,valid

def age_rows(rows, flag, seed):
    rr = np.repeat(rows, 4)
    lo = np.maximum(1, flag[rr])
    if np.any(lo > 143): raise ValueError('Late flags must be excluded before role splitting')
    kk = lo + (np.random.default_rng(seed).random(len(rr)) * (144 - lo)).astype(int)
    assert np.all((kk >= flag[rr]) & (kk <= 143))
    return rr, kk

def roles(eligible, seed):
    pp = np.random.default_rng(seed).permutation(eligible)
    n = int(.4 * len(pp))
    return pp[:n], pp[n:2*n], pp[2*n:]

def selection(score, q):
    k = int(round(q * len(score)))
    a = np.zeros(len(score)); a[np.argsort(-score, kind='stable')[:k]] = 1
    return a, k

def diagnostics(y, pred, ages, rank, velocity):
    def metrics(mask):
        yy, pp = y[mask], pred[mask]
        if not len(yy): return {'n': 0}
        finite = np.isfinite(pp)
        result = {'n': int(len(yy)), 'nonfinite': int((~finite).sum()), 'negative': int((pp < 0).sum())}
        if not finite.all(): return result
        err = np.abs(pp-yy); n = max(1, int(np.ceil(.01*len(yy))))
        valid = (pp > 0) | ((pp == 0) & (yy == 0))
        terms = np.zeros(len(yy)); positive = yy > 0
        ok = valid & positive
        terms[ok] = yy[ok]*np.log(yy[ok]/pp[ok]) - yy[ok]+pp[ok]
        terms[valid & ~positive] = pp[valid & ~positive]
        result.update(rmse=float(np.sqrt(np.mean((pp-yy)**2))), mae=float(err.mean()),
                      relative_mean_bias=float((pp.sum()-yy.sum())/yy.sum()) if yy.sum() else None,
                      mean_observed=float(yy.mean()), mean_prediction=float(pp.mean()),
                      top_1pct_absolute_error_share=float(np.sort(err)[-n:].sum()/err.sum()) if err.sum() else 0.,
                      poisson_deviance_domain_invalid=int((~valid).sum()),
                      mean_poisson_deviance=float(2*terms.mean()) if valid.all() else None)
        return result
    a, _ = selection(rank, .1); b, _ = selection(velocity, .1)
    order = np.argsort(-rank, kind='stable'); bins = np.empty(len(y), int); bins[order] = np.arange(len(y))*10//len(y)
    return {'all': metrics(np.ones(len(y), bool)), 'policy_symmetric_difference': metrics(a != b),
            'age_bands': {str(j): metrics((ages >= lo) & (ages < hi)) for j,(lo,hi) in enumerate(((1,24),(24,48),(48,96),(96,145)))},
            'ranking_deciles': {str(j+1): metrics(bins == j) for j in range(10)}}

def fit_models(p, rank_rows, correction_rows, flag):
    rr, kk = age_rows(rank_rows, flag, 20261109)
    x, n, vel, r = p.at(rr, kk)
    rank = learner(1).fit(x, np.log1p(r))
    cr, ck = age_rows(correction_rows, flag, 20261110)
    xx, nn, vv, yy = p.at(cr, ck)
    g = learner(2).fit(xx, np.log1p(yy))
    # Same training-only first-40k smearing convention as original GBM correction.
    smear = float(np.exp(np.log1p(yy[:40000])-g.predict(xx[:40000])).mean())
    xl = np.column_stack([match_features(p.cum0, cr, ck, p.logfol), np.log(ck/4.)])
    lin = Ridge(alpha=1.).fit(xl, np.log1p(yy))
    sl = float(np.exp(np.log1p(yy)-lin.predict(xl)).mean())
    po = learner(2, 'poisson').fit(xx, yy)
    return {'rank': rank, 'log_gbm': g, 'linear': lin, 'poisson': po, 'smear': smear, 'linear_smear': sl}

def predict(p, fitted, name, rows, ages):
    if name == 'linear':
        xx = np.column_stack([match_features(p.cum0, rows, ages, p.logfol), np.log(np.asarray(ages)/4.)])
        return np.expm1(fitted[name].predict(xx))*fitted['linear_smear']
    xx = p.at(rows, ages)[0]
    val = fitted[name].predict(xx)
    return np.expm1(val)*fitted['smear'] if name == 'log_gbm' else val

def match_calendar(p, donors, targets, ages, flag, created, days):
    """Exact target-local donor standardization; inclusive calendar window; no fallback."""
    matches = np.full((len(targets),20), -1, np.int64)
    distances = np.full(len(targets), np.nan)
    counts = np.zeros(len(targets), int)
    for k in np.unique(ages):
        ix = np.flatnonzero(ages == k)
        dd = donors[flag[donors] <= k]
        xd = match_features(p.cum0, dd, np.full(len(dd),k), p.logfol)
        xt = match_features(p.cum0, targets[ix], np.full(len(ix),k), p.logfol)
        dc = created[dd]
        for loc, j in enumerate(ix):
            ok = (np.abs(dc-created[targets[j]]) <= days*86400) & (dd != targets[j])
            counts[j] = ok.sum()
            if flag[targets[j]] > k or k < 1 or counts[j] < 21: continue
            xx = xd[ok]; pool = dd[ok]
            scale = xx.std(0)+1e-9
            dsq = np.sum(((xx-xt[loc])/scale)**2, axis=1)
            # Stable sort inherits ascending post-ID order, including exact-distance ties.
            best = np.argsort(dsq, kind='stable')[:20]
            matches[j] = pool[best]; distances[j] = np.sqrt(dsq[best]).mean()
        if int(k) % 20 == 0: print('match',days,int(k),len(ix),flush=True)
    keep = np.all(matches >= 0, axis=1)
    if keep.any():
        assert np.all(flag[matches[keep]] <= ages[keep,None])
        assert np.all(np.abs(created[matches[keep]]-created[targets[keep],None]) <= days*86400)
        assert not np.any(matches[keep] == targets[keep,None])
    audit = {'original_n':len(targets),'retained_n':int(keep.sum()),'excluded_n':int((~keep).sum()),
             'minimum_other_eligible_donors':int(counts.min()) if len(counts) else None,
             'distance_mean':float(distances[keep].mean()) if keep.any() else None}
    audit['retained_ids_sha256']=ids_hash(p.ids[targets[keep]])
    audit['excluded_ids_sha256']=ids_hash(p.ids[targets[~keep]])
    audit['excluded_characteristics']={'n':int((~keep).sum()),
        'age_bins':ages[~keep].tolist(),'creation_month_counts':{str(m):int(n) for m,n in zip(*np.unique(created[targets[~keep]].astype('datetime64[s]').astype('datetime64[M]').astype(str),return_counts=True))}}
    return keep, matches, distances, audit

def placebo(p, untreated, treated, ages, flag, month, ventile_reference=None):
    first = p.cum0[:,4]
    reference=np.r_[untreated,treated] if ventile_reference is None else ventile_reference
    cuts = np.unique(np.quantile(first[reference], np.arange(1,20)/20))
    vent = np.searchsorted(cuts, first, side='right')
    rng = np.random.default_rng(20261107)
    rr, kk = [], []; empty = 0
    pools = {(int(m),int(v)): ages[(month[treated] == m)&(vent[treated] == v)]
             for m in np.unique(month[treated]) for v in np.unique(vent[treated])}
    for row in untreated:
        pool = pools.get((int(month[row]),int(vent[row])),np.array([],int))
        pool = pool[pool >= flag[row]]
        if not len(pool): empty += 1; continue
        rr.append(row); kk.append(rng.choice(pool))
    choice = rng.choice(len(rr), min(len(treated),len(rr)),replace=False)
    rr,kk = np.asarray(rr)[choice],np.asarray(kk)[choice]
    order = np.argsort(p.ids[rr], kind='stable')
    return rr[order],kk[order], {'empty_eligible_age_pool':empty,'candidates_with_age':len(untreated)-empty,
                               'sampled_n':len(rr),'ventile_edges':cuts.tolist()}

def standardize(tr,tk,pr,pk,month):
    def cell(rows,ages): return (month[rows]-month.min())*4 + np.searchsorted([24,48,96],ages,side='right')
    tc, pc = cell(tr,tk),cell(pr,pk)
    cells = np.union1d(tc,pc); supported = [c for c in cells if (tc==c).sum()>=20 and (pc==c).sum()>=20]
    tkeep,pkeep = np.isin(tc,supported),np.isin(pc,supported)
    weights=np.zeros(len(pr)); records=[]
    for c in cells:
        nt,np_ = int((tc==c).sum()),int((pc==c).sum())
        r = (nt/tkeep.sum())/(np_/pkeep.sum()) if c in supported else None
        if r is not None: weights[pc==c]=r
        records.append({'cell':int(c),'treated_n':nt,'placebo_n':np_,'supported':c in supported,'placebo_weight':r})
    w=weights[pkeep]; ess=float(w.sum()**2/(w@w)) if len(w) else 0.
    gate=bool(len(w) and w.max()<=5 and ess>=.5*len(w))
    return tkeep,pkeep,weights, {'cells':records,'treated_retained_n':int(tkeep.sum()),'placebo_retained_n':int(pkeep.sum()),
        'target_mass_lost':float(1-tkeep.mean()),'mean_placebo_weight':float(w.mean()) if len(w) else None,
        'max_weight':float(w.max()) if len(w) else None,'ess':ess,'weight_support_gate':gate}

def evaluate(p, fitted, dataset, created, month, blocks, nblocks, draws):
    if any(len(dataset[tag][0])==0 for tag in ('treated','placebo')):
        return {'status':'unsupported_empty_cohort','group_counts':{tag:len(dataset[tag][0]) for tag in dataset}},{}
    cache={}; out={}
    for tag in ('treated','placebo'):
        rows,ages,mm=dataset[tag]
        x,n,vel,y=p.at(rows,ages); rank=fitted['rank'].predict(x)
        if not np.isfinite(rank).all():
            write(OUT/'RANK-FAILURE.json',{'status':'unsupported_nonfinite_ranking','group':tag,'nonfinite_n':int((~np.isfinite(rank)).sum())})
            raise RuntimeError('Nonfinite ranking: no policy ordering/effect result supported; receipt saved')
        cache[tag]={'rows':rows,'ages':ages,'matches':mm,'observed':y,'rank':rank,'velocity':vel}
        out[tag]={'n':len(rows),'corrections':{}}
    t,pb=cache['treated'],cache['placebo']
    tkeep,pkeep,pw,support=standardize(t['rows'],t['ages'],pb['rows'],pb['ages'],month)
    edges=np.quantile(-t['rank'][tkeep],np.arange(1,10)/10) if tkeep.any() else np.array([])
    out['standardization']=support; out['standardization']['score_edges']=edges.tolist()
    for tag,keep,weight in (('treated',tkeep,tkeep.astype(float)),('placebo',pkeep,pw)):
        c=cache[tag]; dec=np.searchsorted(edges,-c['rank'],side='right'); c['dec']=dec;c['standard_weight']=weight
        composition=[]
        for j in range(10):
            ok=(dec==j)&keep; ww=weight[ok]; rows=c['rows'][ok]
            composition.append({'bin':j+1,'n':int(ok.sum()),'weight_sum':float(ww.sum()),
                'weighted_mean_age_h':float(ww@c['ages'][ok]/ww.sum()/4) if ww.sum() else None,
                'weighted_month_mass':{str(m):float(ww[month[rows]==m].sum()/ww.sum()) for m in np.unique(month[rows])} if ww.sum() else {}})
        out[tag]['standardized_score_bin_composition']=composition
    for name in NAMES:
        joint_policy={}; slopes={}; rawslopes={}
        for tag in ('treated','placebo'):
            c=cache[tag]; rows,ages,mm=c['rows'],c['ages'],c['matches']
            mt=predict(p,fitted,name,rows,ages); md=np.empty(mm.shape)
            for k in np.unique(ages):
                ix=np.flatnonzero(ages==k); uniq,inv=np.unique(mm[ix].ravel(),return_inverse=True)
                md[ix]=predict(p,fitted,name,uniq,np.full(len(uniq),k))[inv].reshape(len(ix),20)
            raw=p.V[mm]-p.cum0[mm,ages[:,None]]; residual=raw-md
            r0=mt+residual.mean(1); delta=r0-c['observed']
            c[name+'_mt']=mt;c[name+'_residual']=residual
            if not (np.isfinite(mt).all() and np.isfinite(md).all() and np.isfinite(r0).all()):
                failure={'status':'unsupported_nonfinite_correction','target_predictions_nonfinite':int((~np.isfinite(mt)).sum()),
                         'donor_predictions_nonfinite':int((~np.isfinite(md)).sum()),'counterfactual_nonfinite':int((~np.isfinite(r0)).sum())}
                out[tag]['corrections'][name]=failure
                failed=np.full(len(draws),np.nan);valid=np.zeros(len(draws),bool)
                slopes[tag]=(None,failed,valid);rawslopes[tag]=(None,failed,valid)
                for q in (.05,.1,.2): joint_policy.setdefault(str(q),[]).append((np.nan,failed))
                continue
            result={'aggregate_reduction_ratio':float(delta.sum()/r0.sum()) if r0.sum()>0 and np.isfinite(r0).all() else None,
                    'nonpositive_counterfactuals':int((r0<=0).sum()),'nonfinite_counterfactuals':int((~np.isfinite(r0)).sum()),'policy':{}}
            if tag=='placebo': result['raw_forecast_diagnostics']=diagnostics(c['observed'],mt,ages,c['rank'],c['velocity'])
            for q in (.05,.1,.2):
                ia,kq=selection(c['rank'],q);ib,_=selection(c['velocity'],q);w=(ia-ib)/kq
                num,_=block_contributions(rows,mm,mt-c['observed'],mt,residual,w[:,None],blocks,nblocks)
                assert np.isclose(num.sum(),w@delta,rtol=1e-8,atol=1e-6)
                ds=draws@num[:,0]; result['policy'][str(q)]=range_summary(w@delta,ds)
                result['policy'][str(q)].update(k=kq,symmetric_difference_n=int((ia!=ib).sum()),
                    decomposition={'observed':float(-w@c['observed']),'raw_donor':float(w@raw.mean(1)),
                                   'target_correction':float(w@mt),'donor_correction':float(-w@md.mean(1))},
                    absolute_contribution_top1pct_share=float(np.sort(np.abs(w*delta))[-max(1,int(np.ceil(.01*len(w)))):].sum()/np.abs(w*delta).sum()) if np.abs(w*delta).sum() else 0.)
                joint_policy.setdefault(str(q),[]).append((float(w@delta),ds))
            weights=np.column_stack([(c['dec']==j)*c['standard_weight'] for j in range(10)])
            num,den=block_contributions(rows,mm,mt-c['observed'],mt,residual,weights,blocks,nblocks)
            counts=np.array([np.count_nonzero(weights[:,j]) for j in range(10)])
            point,bs,valid=slope_summary(num.sum(0),den.sum(0),draws@num,draws@den,counts)
            if not support['weight_support_gate'] or len(edges)!=9: point=None;valid[:]=False
            result['standardized_ratio_gradient']=range_summary(point,bs,valid)
            result['standardized_ratio_gradient'].update(score_bin_counts=counts.tolist(),denominators=den.sum(0).tolist())
            slopes[tag]=(point,bs,valid)
            rawedges=np.quantile(-t['rank'],np.arange(1,10)/10)
            rawdec=np.searchsorted(rawedges,-c['rank'],side='right')
            rw=np.column_stack([(rawdec==j).astype(float) for j in range(10)])
            rn,rd=block_contributions(rows,mm,mt-c['observed'],mt,residual,rw,blocks,nblocks)
            rc=np.array([np.count_nonzero(rw[:,j]) for j in range(10)])
            rp,rb,rv=slope_summary(rn.sum(0),rd.sum(0),draws@rn,draws@rd,rc)
            result['unstandardized_common_ratio_gradient']=range_summary(rp,rb,rv)
            result['unstandardized_common_ratio_gradient'].update(score_bin_counts=rc.tolist(),denominators=rd.sum(0).tolist(),score_edges=rawedges.tolist())
            rawslopes[tag]=(rp,rb,rv)
            out[tag]['corrections'][name]=result
        out.setdefault('joint',{})[name]={'policy':{q:range_summary(v[0][0]-v[1][0],v[0][1]-v[1][1]) for q,v in joint_policy.items()},
            'standardized_ratio_gradient':range_summary(slopes['treated'][0]-slopes['placebo'][0] if all(slopes[t][0] is not None for t in slopes) else None,
                      slopes['treated'][1]-slopes['placebo'][1],slopes['treated'][2]&slopes['placebo'][2])}
        out['joint'][name]['unstandardized_common_ratio_gradient']=range_summary(
            rawslopes['treated'][0]-rawslopes['placebo'][0] if all(rawslopes[tag][0] is not None for tag in rawslopes) else None,
            rawslopes['treated'][1]-rawslopes['placebo'][1],rawslopes['treated'][2]&rawslopes['placebo'][2])
    return out,cache

def landmark_feasibility(p, flag, created):
    ans={}
    for h in (2,6,12):
        eligible=(created>=_ts('2024-01-01'))&(flag<=h*4)&((p.group=='untreated')|(p.delay_h>=h))
        start=eligible&(p.group=='treated')&(p.delay_h>=h)&(p.delay_h<h+.25)
        defer=eligible&~start
        ans[str(h)]={'eligible_n':int(eligible.sum()),'initiate_within_next_15min':int(start.sum()),
            'defer_n':int(defer.sum()),'deferral_later_display_n':int((defer&(p.group=='treated')&(p.delay_h>=h+.25)&(p.delay_h<36)).sum()),
            'scope':'Timing feasibility only; deferral includes natural-course later display; no ATT fitted.'}
    return ans

def main():
    OUT.mkdir(parents=True,exist_ok=True);WORK.mkdir(parents=True,exist_ok=True)
    started=time.time();p=Panel();z=np.load(Path(PROC)/'x_panel.npz');p.flag_h=z['flag_h']
    created=z['created_s'].astype(np.int64); flag=np.where(np.isfinite(p.flag_h),np.ceil(p.flag_h*4),1000000).astype(int)
    print('panel loaded',len(created),'keys',z.files,flush=True)
    ids=z['ids'];p.ids=ids
    # IDs sorting, not arbitrary panel ordering, determines all ties and role RNG input.
    idorder=np.argsort(ids,kind='stable'); position=np.empty(len(ids),int);position[idorder]=np.arange(len(ids))
    cutoff=_ts('2024-01-01'); hist=idorder[(p.group[idorder]=='untreated')&(p.flag_h[idorder]<36)&(created[idorder]+36*3600<cutoff)&(flag[idorder]<=143)]
    untreated=idorder[(p.group[idorder]=='untreated')&(created[idorder]>=cutoff)&(p.flag_h[idorder]<36)]
    treated=idorder[(p.group[idorder]=='treated')&(created[idorder]>=cutoff)]
    age=np.floor(np.nan_to_num(p.delay_h[treated],nan=1000)*4).astype(int)
    good=(age>=8)&(age<=132)&(flag[treated]<=age);treated,age=treated[good],age[good]
    month=created.astype('datetime64[s]').astype('datetime64[M]').astype(int)
    rawbinding={str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path):sha(path) for path in (Path(PROC)/'x_panel.npz',Path(__file__),ROOT/'artifact/code/core.py',ROOT/'artifact/code/config.json',ROOT/'artifact/code/x_effects.py',ROOT/'artifact/code/x_queue.py',ROOT/'artifact/code/x_experiment.py',ROOT/'artifact/code/revision_joint.py',PROTOCOL,AMENDMENT)}
    environment={'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__,
                 'OMP_NUM_THREADS':os.environ['OMP_NUM_THREADS'],'OPENBLAS_NUM_THREADS':os.environ['OPENBLAS_NUM_THREADS'],'MKL_NUM_THREADS':os.environ['MKL_NUM_THREADS']}
    signature=hashlib.sha256(json.dumps({'source_hashes':rawbinding,'environment':environment},sort_keys=True).encode()).hexdigest()
    binding={'signature':signature,'source_hashes':rawbinding,'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__,
        'seeds':list(SEEDS),'historical_eligible_n':len(hist),'evaluation_untreated_n':len(untreated),'evaluation_treated_before_support_n':len(treated),
        'historical_ids_sha256':ids_hash(ids[hist]),'environment':environment,'original_figures_and_manuscript':'not read as outputs; never written','status':'pre_fit'}
    manifest=WORK/'binding.json'
    if manifest.exists() and json.loads(manifest.read_text())['signature']!=signature: raise RuntimeError('Cache binding changed: use a separately versioned work/output directory')
    write(manifest,binding);write(OUT/'execution_manifest.json',binding)
    write(OUT/'landmark_feasibility.json',landmark_feasibility(p,flag,created))
    matchfile=WORK/'matches.npz';auditfile=OUT/'matching_support.json'
    if matchfile.exists():
        zz=np.load(matchfile); cohorts={k:zz[k] for k in zz.files};audits=json.loads(auditfile.read_text())
    else:
        ventile_reference=idorder[(created[idorder]>=cutoff)&np.isin(p.group[idorder],['treated','untreated'])]
        keep,mm,dist,audit=match_calendar(p,untreated,treated,age,flag,created,28)
        treated,age,mm=treated[keep],age[keep],mm[keep]
        pr,pk,pa=placebo(p,untreated,treated,age,flag,month,ventile_reference)
        kp,pm,pd,ap=match_calendar(p,untreated,pr,pk,flag,created,28)
        cohorts={'treated_rows':treated,'treated_ages':age,'treated_28':mm,'placebo_rows':pr[kp],'placebo_ages':pk[kp],'placebo_28':pm[kp]}
        audits={'treated_28':audit,'placebo_sampler':pa,'placebo_28':ap}
        for days in (7,56):
            for tag in ('treated','placebo'):
                rr,kk=cohorts[tag+'_rows'],cohorts[tag+'_ages']
                keep,mm,dd,aa=match_calendar(p,untreated,rr,kk,flag,created,days)
                cohorts[tag+'_'+str(days)]=mm;cohorts[tag+'_'+str(days)+'_keep']=keep;audits[tag+'_'+str(days)]=aa
        np.savez_compressed(matchfile,**cohorts);write(auditfile,audits)
    # Reconstruct matches independently for integrity, no ranking/nuisance dependency.
    for tag in ('treated','placebo'):
        rr,kk=cohorts[tag+'_rows'],cohorts[tag+'_ages']; sample=np.arange(0,len(rr),max(1,len(rr)//101))
        keep,mm,_,_=match_calendar(p,untreated,rr[sample],kk[sample],flag,created,28)
        assert keep.all() and np.array_equal(mm,cohorts[tag+'_28'][sample])
    createdweek=created//(7*86400); _,blocks=np.unique(createdweek,return_inverse=True);nblocks=blocks.max()+1
    used=np.unique(blocks[np.r_[untreated,treated]])
    draws=np.zeros((2000,nblocks))
    rng=np.random.default_rng(20261116)
    for j in range(len(draws)): draws[j,used]=np.bincount(rng.integers(0,len(used),len(used)),minlength=len(used))
    allsummary={}
    for seed in SEEDS:
        output=OUT/f'seed-{seed}.json'
        if output.exists(): allsummary[str(seed)]=json.loads(output.read_text());continue
        ra,co,va=roles(hist,seed)
        rolemeta={'seed':seed,'counts':list(map(len,(ra,co,va))),'id_hashes':list(map(lambda r:ids_hash(ids[r]),(ra,co,va))),
                  'age_rng_seeds':[20261109,20261110,20261108],'model_random_states':[1,2],'fitting_started':False,'binding':signature}
        write(OUT/f'roles-{seed}.json',rolemeta)
        modelpath=WORK/f'models-{seed}.pkl'
        if modelpath.exists(): fitted=pickle.loads(modelpath.read_bytes())
        else:
            fitted=fit_models(p,ra,co,flag);modelpath.write_bytes(pickle.dumps(fitted))
        print('fitted seed',seed,'seconds',round(time.time()-started),flush=True)
        vr,vk=age_rows(va,flag,20261108);vx,vn,vvel,vy=p.at(vr,vk);vs=fitted['rank'].predict(vx)
        validation={name:diagnostics(vy,predict(p,fitted,name,vr,vk),vk,vs,vvel) for name in NAMES}
        dataset={tag:(cohorts[tag+'_rows'],cohorts[tag+'_ages'],cohorts[tag+'_28']) for tag in ('treated','placebo')}
        result,cache=evaluate(p,fitted,dataset,created,month,blocks,nblocks,draws)
        result.update(seed=seed,validation=validation,scope='Exploratory temporal evaluation held out from fitting, fixed-estimator creation-week sensitivity; not population CI.',binding=signature)
        if seed==SEEDS[0]:
            result['calendar_sensitivity']={}
            for days in (7,56):
                ds={tag:(cohorts[tag+'_rows'][cohorts[tag+'_'+str(days)+'_keep']],cohorts[tag+'_ages'][cohorts[tag+'_'+str(days)+'_keep']],cohorts[tag+'_'+str(days)][cohorts[tag+'_'+str(days)+'_keep']]) for tag in ('treated','placebo')}
                sr,_=evaluate(p,fitted,ds,created,month,blocks,nblocks,draws);result['calendar_sensitivity'][str(days)]=sr
            save={tag+'_'+key:value for tag,cc in cache.items() for key,value in cc.items()}
            save['created_s']=created; np.savez_compressed(WORK/'primary_pairs.npz',**save)
        write(output,result);allsummary[str(seed)]=result
        print('evaluated seed',seed,'seconds',round(time.time()-started),flush=True)
    write(OUT/'summary.json',{'binding':signature,'wall_seconds':time.time()-started,'scope':'Supplement to preserved original 26,523-post cohort; no full-cohort headline replacement.',
         'matching_support':audits,'seeds':allsummary,'conditional_range_draws':2000,'week_definition':'UTC Unix-epoch anchored seven-day creation blocks; shared actual identity across roles'})
    print('COMPLETE',round(time.time()-started),flush=True)

if __name__=='__main__': main()
