"""Reviewer-requested diagnostics; aggregate outputs only (private inputs never packaged).
Run with OMP_NUM_THREADS=3 python revision_analysis.py {effects,rolling,optimal,all}.
The legacy manuscript estimates are preserved; this file records independent sensitivity runs.
"""
import argparse, hashlib, json, time, platform
import sklearn, scipy
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold
from x_experiment import Panel, NB
from x_queue import training_rows, learner, run_queue, _ts, EPOCH, simulate
from x_effects import match_features
from core import CFG, PROC, RES

ROOT = Path(__file__).resolve().parents[1]
SEED = CFG['seed'] + 810
SOURCE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def save(name, obj):
    obj['provenance'] = {'seed': SEED, 'script_sha256': SOURCE_SHA,
                         'versions': {'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__},
                         'panel_sha256': hashlib.sha256((Path(PROC)/'x_panel.npz').read_bytes()).hexdigest()}
    (Path(RES)/name).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')

def load():
    p = Panel(); z = np.load(Path(PROC)/'x_panel.npz'); p.flag_h = z['flag_h']
    return p,z

def nearest(p, donors, targets, kk, count=40, metric='euclidean'):
    M=np.empty((len(targets),count),int); dist=np.empty(M.shape)
    for k in np.unique(kk):
        sel=np.flatnonzero(kk==k); d=donors[np.ceil(p.flag_h[donors]*4)<=k]
        if len(d)<count: raise ValueError('Insufficient eligible donors; no fallback to unflagged posts')
        xd=match_features(p.cum0,d,np.full(len(d),k),p.logfol)
        xt=match_features(p.cum0,targets[sel],np.full(len(sel),k),p.logfol)
        sd=xd.std(0)+1e-9; avg=xd.mean(0)
        nn=NearestNeighbors(n_neighbors=count,metric=metric,n_jobs=1).fit((xd-avg)/sd)
        dd,ii=nn.kneighbors((xt-avg)/sd); M[sel]=d[ii];dist[sel]=dd
    return M,dist

def fit_remaining(p, rows, rng):
    x,_,_,y=training_rows(p,rows,rng)
    m=learner(1).fit(x,np.log1p(y))
    sm=float(np.exp(np.log1p(y[:40000])-m.predict(x[:40000])).mean())
    return m,sm

def predict(p,m,sm,rows,k):
    return np.expm1(m.predict(p.at(rows,np.broadcast_to(k,len(rows)))[0]))*sm

def counterfactual(p,m,sm,M,T,k):
    mt=predict(p,m,sm,T,k); residual=np.empty(M.shape)
    for age in np.unique(k):
        ix=np.flatnonzero(k==age); d,inv=np.unique(M[ix],return_inverse=True)
        rd=p.V[d]-p.cum0[d,age]-predict(p,m,sm,d,age)
        residual[ix]=rd[inv].reshape(len(ix),M.shape[1])
    return mt+residual.mean(1),mt,residual

def ratio(y,r0): return float(1-y.sum()/r0.sum())
def interval(x): return np.quantile(x,[.025,.975]).tolist()

def effects():
    p,z=load(); rng=np.random.default_rng(CFG['seed'])
    u=np.flatnonzero((p.group=='untreated')&(p.flag_h<36)); h=rng.random(len(u))<.5
    h1,h2=u[h],u[~h]; m,sm=fit_remaining(p,h1,rng)
    T=np.flatnonzero(p.group=='treated'); k=np.floor(p.delay_h[T]*4).astype(int)
    ok=(k>=8)&(k<=132)&(np.ceil(p.flag_h[T]*4)<=k); T,k=T[ok],k[ok]
    M,dist=nearest(p,h2,T,k); Y=p.V[T]-p.cum0[T,k]
    R0,mt,resid=counterfactual(p,m,sm,M[:,:20],T,k)
    legacy=json.loads((Path(RES)/'x_effects.json').read_text())['noted_biascorr']['rho_hat']
    out={'n':len(T),'legacy_rho':legacy,'reconstructed_rho':ratio(Y,R0),'reconstruction_difference':ratio(Y,R0)-legacy,
         'bootstrap_scope':'Creation-week blocks jointly weight treated posts and reused donor residual contributions. Forecasts, matches, score thresholds held fixed. Additional refits below are split-sample sensitivity, not confidence intervals.',
         'matching_variants':[]}
    print('reconstructed',out['reconstructed_rho'],'legacy',legacy,flush=True)
    for metric in ['euclidean','manhattan']:
        MM,dd=(M,dist) if metric=='euclidean' else nearest(p,h2,T,k,metric=metric)
        for count in [5,10,20,40]:
            r0,_,_=counterfactual(p,m,sm,MM[:,:count],T,k)
            for cal in ([None,.5,1.] if count==20 else [None]):
                keep=np.ones(len(T),bool) if cal is None else dd[:,count-1]<=cal
                out['matching_variants'].append({'metric':metric,'donors':count,'max_neighbor_distance_caliper':cal,'n':int(keep.sum()),
                    'retained_fraction':float(keep.mean()),'rho':ratio(Y[keep],r0[keep]),'mean_delta':float((r0-Y)[keep].mean())})
        print('matching',metric,flush=True)
    # Block influence contributions: each donor's residual follows its own creation week,
    # including all of its reused appearances and matching ages; target terms follow target week.
    created=z['created_s']; weeks=(created-_ts('2022-12-26T00:00:00'))//(7*86400)
    _,w=np.unique(weeks,return_inverse=True); nw=w.max()+1
    numerator=np.bincount(w[T],weights=mt-Y,minlength=nw)+np.bincount(w[M[:,:20]].ravel(),weights=(resid/20).ravel(),minlength=nw)
    denominator=np.bincount(w[T],weights=mt,minlength=nw)+np.bincount(w[M[:,:20]].ravel(),weights=(resid/20).ravel(),minlength=nw)
    rng=np.random.default_rng(SEED); boot=rng.integers(nw,size=(2000,nw)); den=denominator[boot].sum(1)
    rho_b=numerator[boot].sum(1)/den
    out['week_block']={'n_blocks':int(nw),'replicates':2000,'rho':ratio(Y,R0),'percentile_sensitivity_interval':interval(rho_b),
                       'nonpositive_denominator_replicates':int((den<=0).sum()),'donor_reuse_max':int(np.bincount(M[:,:20].ravel()).max())}
    # Formal bias function: R0_true=(1-b) R0, b<1; aggregate downward bias erases effect at b=rho.
    out['hidden_bias']={'definition':'Mean R0_true=(1-b)*mean R0; rho(b)=1-(1-rho_hat)/(1-b). b is the fractional downward correction to the estimated counterfactual mean, not a treatment-odds Gamma.',
        'negative_counterfactual_estimates':int((R0<0).sum()),'tipping_point_b':ratio(Y,R0),'block_lower_limit_tipping_b':float(np.quantile(rho_b,.025)),
        'grid':[{'b':b,'rho':1-(1-ratio(Y,R0))/(1-b),'block_interval':interval(1-(1-rho_b)/(1-b))} for b in [-.25,0,.1,.2,.3,.4,.5,.6]]}
    score=m.predict(p.at(T,k)[0]); vel=p.at(T,k)[2]; nsel=round(.1*len(T))
    a=np.zeros(len(T));b=np.zeros(len(T));a[np.argsort(-score)[:nsel]]=1;b[np.argsort(-vel)[:nsel]]=1
    weight=(a-b)/nsel; gap=float(weight@(R0-Y)); scale=float(np.abs(weight*R0).sum())
    out['hidden_bias']['remaining_vs_velocity']={'gap_reposts':gap,'adversarial_relative_bias_tipping':abs(gap)/scale,
        'definition':'For additive bias corrections |c_i|<=epsilon*|R0_i|, absolute error in the fixed top-10% rule contrast is bounded by epsilon*sum_i |w_i R0_i|; this is a worst-case algebraic bound, not a calibrated confounder strength.'}
    # Covariate balance: fixed pre-match denominator with risk-set control distribution.
    tf=pd.read_parquet(ROOT/'data/raw/chuai_osf/tweet_feature_data.parquet').set_index('tweet_id').reindex(z['ids'])
    fields={'log_followers':p.logfol,'verified':p.verified,'first_note_hours':p.flag_h}
    for col in ['user_following_count','user_account_age_days']:
        fields['log1p_'+col]=np.log1p(tf[col].to_numpy(float))
    for col in ['tweet_topic_is_economy','tweet_topic_is_health','tweet_topic_is_politics','tweet_topic_is_science']:
        fields[col]=tf[col].to_numpy(float)
    # Annotator ratings are final snapshot features, not timestamped pre-display histories.
    out['availability']={'language':'Not present in any acquired panel table; public note tables cannot be linked to anonymised post IDs.',
        'rating_trajectory':'Unavailable. Snapshot rating count, helpfulness and core-score fields lack pre-display histories; excluded to avoid post-treatment conditioning.',
        'topics':'Four nonexclusive indicators in the post-feature release.', 'author':'Followers, verification, following count, account age; no author identity released.'}
    bal=[]
    def balance_row(name, xt, xd, xu, missing_t=0, missing_d=0):
        vt=np.nanvar(xt); vu=np.nanvar(xu); sd=np.sqrt((vt+vu)/2)
        before=float((np.nanmean(xt)-np.nanmean(xu))/sd) if sd>0 else None
        after=float((np.nanmean(xt)-np.nanmean(xd))/sd) if sd>0 else None
        return {'feature':name,'smd_before':before,'smd_after':after,'treated_mean':float(np.nanmean(xt)),
                'matched_mean':float(np.nanmean(xd)),'missing_treated':int(missing_t),'missing_matched_slots':int(missing_d)}
    # Large deterministic risk-set sample, one eligible control per target, used only for balance denominator.
    control=np.empty(len(T),int)
    for age in np.unique(k):
        ix=np.flatnonzero(k==age); d=h2[np.ceil(p.flag_h[h2]*4)<=age]; control[ix]=rng.choice(d,len(ix))
    for name,f in fields.items():
        bal.append(balance_row(name,f[T],f[M[:,:20]].ravel(),f[control],np.isnan(f[T]).sum(),np.isnan(f[M[:,:20]]).sum()))
    for lag in [0,2,4,8,16]:
        xt=np.log1p(p.cum0[T,np.maximum(k-lag,0)]);xd=np.log1p(p.cum0[M[:,:20],np.maximum(k-lag,0)[:,None]]).ravel()
        xu=np.log1p(p.cum0[control,np.maximum(k-lag,0)])
        bal.append(balance_row('log_reposts_k_minus_'+str(lag),xt,xd,xu))
    out['balance']=bal
    groups={name:fields[name][T]==1 for name in fields if name.startswith('tweet_topic')}
    for lo,hi in [(2,6),(6,12),(12,24),(24,33.25)]:groups[f'display_age_{lo}_{hi}h']=(k/4>=lo)&(k/4<hi)
    gap_h=p.delay_h[T]-p.flag_h[T]
    for lo,hi in [(0,3),(3,6),(6,12),(12,36)]:groups[f'flag_to_display_{lo}_{hi}h']=(gap_h>=lo)&(gap_h<hi)
    out['heterogeneity']=[]
    for name,keep in groups.items():
        cn=np.bincount(w[T[keep]],weights=(R0-Y)[keep],minlength=nw)
        cd=np.bincount(w[T[keep]],weights=R0[keep],minlength=nw)
        bs=cn[boot].sum(1)/cd[boot].sum(1)
        out['heterogeneity'].append({'group':name,'n':int(keep.sum()),'rho':ratio(Y[keep],R0[keep]),'target_week_fixed_match_interval':interval(bs)})
    save('revision_effects.json',out)
    # Independently resplit untreated training/donor halves; refit and reconstruct all matches.
    out['refit_split_sensitivity']=[]
    for s in range(5):
        rr=np.random.default_rng(SEED+100+s); hh=rr.random(len(u))<.5
        mm,ss=fit_remaining(p,u[hh],rr); mat,_=nearest(p,u[~hh],T,k,count=20)
        r0,_,_=counterfactual(p,mm,ss,mat,T,k)
        out['refit_split_sensitivity'].append({'seed':SEED+100+s,'rho':ratio(Y,r0)})
        print('refit',s,ratio(Y,r0),flush=True);save('revision_effects.json',out)
    # Cross-fitted augmented ATT on an explicitly defined pseudo-age control sample.
    # Each untreated post occurs once; control age is sampled from treated ages conditional on flag eligibility.
    C=u.copy(); kc=np.empty(len(C),int)
    for i,fl in enumerate(np.ceil(p.flag_h[C]*4).astype(int)):
        eligible=k[k>=fl];kc[i]=rng.choice(eligible) if len(eligible) else -1
    C,kc=C[kc>=0],kc[kc>=0]; rows=np.r_[T,C];ages=np.r_[k,kc];A=np.r_[np.ones(len(T)),np.zeros(len(C))]
    X=p.at(rows,ages)[0]; extras=np.column_stack([fields[f][rows] for f in fields if f not in ['log_followers','verified']]);X=np.column_stack([X,extras])
    YY=p.V[rows]-p.cum0[rows,ages];prop=np.empty(len(rows));mu=np.empty(len(rows))
    for tr,te in StratifiedKFold(3,shuffle=True,random_state=SEED).split(X,A):
        clf=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,min_samples_leaf=100,random_state=SEED).fit(X[tr],A[tr])
        reg=HistGradientBoostingRegressor(loss='poisson',max_iter=150,max_leaf_nodes=15,min_samples_leaf=100,random_state=SEED).fit(X[tr[A[tr]==0]],YY[tr[A[tr]==0]])
        prop[te]=clf.predict_proba(X[te])[:,1];mu[te]=reg.predict(X[te])
    out['doubly_robust']={'design':'Three-fold post-level cross-fit ATT; one untreated pseudo-age per post sampled from observed treated ages conditional on first-note eligibility. Different control sampling and richer adjustment than matching; requires exchangeability and positivity for this constructed age distribution.',
        'n_treated':len(T),'n_controls':len(C),'propensity_quantiles':np.quantile(prop,[0,.01,.5,.99,1]).tolist(),'variants':[]}
    for clip in [.01,.025,.05]:
        e=np.clip(prop,clip,1-clip);odds=e/(1-e);nt=A.sum();cf=(A*mu+(1-A)*odds*(YY-mu)).sum()/nt
        out['doubly_robust']['variants'].append({'clip':clip,'counterfactual_mean':float(cf),'mean_effect':float(cf-YY[A==1].mean()),
            'rho':float(1-YY[A==1].mean()/cf),'fraction_clipped':float(((prop<clip)|(prop>1-clip)).mean()),
            'control_weight_ess':float(odds[A==0].sum()**2/(odds[A==0]**2).sum())})
    save('revision_effects.json',out);print('effects complete',flush=True)


def rolling():
    p,z=load();created=z['created_s'];U=(p.group=='untreated')&(p.flag_h<36)
    out={'scope':'Untreated-only monthly arrival cohorts, separate queues emptied at each month boundary with 36h follow-up. Avoids estimated post-display paths; does not rerun the main all-flagged population. Never-displayed status is retrospective.',
         'capacity':.1,'lag_h':0,'rho':.461,'months':[],'seeds':[0],
         'training':'Only posts whose 36h observation ends strictly before the month origin. Fixed comparator uses the same rule at 2024-01-01. HOaRC gamma=500 and Hawkes beta=2/h fixed from legacy pre-2024 validation.'}
    def fit(rows,seed=0):
        x,n,v,r=training_rows(p,rows,np.random.default_rng(CFG['seed']))
        return {'V':learner(seed).fit(x,np.log1p(v)),'R':learner(seed).fit(x,np.log1p(r)),'Vp':learner(seed,'poisson').fit(x,v)}, {500:learner(seed).fit(x,np.log1p(np.minimum(r,500)))}
    fixed_rows=np.flatnonzero(U&(created+36*3600<_ts('2024-01-01T00:00:00')));fixed,fg=fit(fixed_rows)
    for month in range(1,7):
        start=_ts(f'2024-{month:02d}-01T00:00:00');end=_ts(f'2024-{month+1:02d}-01T00:00:00')
        tr=np.flatnonzero(U&(created+36*3600<start));rows=np.flatnonzero(U&(created>=start)&(created<end))
        mods,gm=(fixed,fg) if month==1 else fit(tr)
        entry={'month':f'2024-{month:02d}','n_train':len(tr),'n_eval':len(rows),'last_eval_creation_date':str(np.datetime64(int(created[rows].max()),'s')),'max_training_observation_s':int((created[tr]+36*3600).max()),'origin_s':int(start)}
        # Forecast metrics use one common evaluation age per post, drawn independently of outcomes.
        rr=np.random.default_rng(SEED+month);lo=np.clip(np.ceil(p.flag_h[rows]*4).astype(int),1,NB-1);kk=lo+(rr.random(len(rows))*(NB-lo)).astype(int)
        x,n,vel,y=p.at(rows,kk);entry['forecast']={}
        for tag,mm in [('fixed',fixed),('rolling',mods)]:
            pred=mm['R'].predict(x);entry['forecast'][tag]={'rmse_log1p':float(np.sqrt(np.mean((pred-np.log1p(y))**2))),
                'mae_count_naive_backtransform':float(np.mean(np.abs(np.expm1(pred)-y))),
                'spearman_remaining':float(pd.Series(pred).corr(pd.Series(y),method='spearman'))}
        entry['queue']={}
        for tag,mm,gg in [('fixed',fixed,fg),('rolling',mods,gm)]:
            if month==1 and tag=='rolling':entry['queue'][tag]=entry['queue']['fixed'];continue
            r,_,_=run_queue(p,z,rows,p.cum0[rows].astype(float),mm,gg,[2.],{'const':lambda f:np.full(len(f),.461)},[('const',.1,0.)],0)
            r=r[('const',.1,0.)];oracle=r['greedy_oracle'][0].sum()
            entry['queue'][tag]={name:float(vals[0].sum()/oracle) for name,vals in r.items()}
            entry['queue'][tag]['oracle_value']=float(oracle)
        out['months'].append(entry);save('revision_rolling.json',out);print('rolling',month,entry['forecast'],flush=True)
    print('rolling complete',flush=True)


def optimal():
    p,z=load();created=z['created_s'];out={'scope':'First full week of January, March, May 2024, untreated posts created in the week; no carry-in, full 36h follow-up. Same constant capacity clock and eligibility for greedy and optimum.',
        'solver':'HiGHS linear program of bipartite post-epoch assignment; constraint matrix is totally unimodular. Unit post capacity and integer epoch capacities imply an integral optimum.', 'capacity':.1,'lag_h':0,'rho':.461,'weeks':[]}
    for date in ['2024-01-01','2024-03-04','2024-05-06']:
        start=_ts(date+'T00:00:00');rows=np.flatnonzero((p.group=='untreated')&(p.flag_h<36)&(created>=start)&(created<start+7*86400));cum=p.cum0[rows];cr=created[rows];V=cum[:,-1]
        arr=cr+p.flag_h[rows]*3600;T0=int(np.floor(arr.min()/900)*900);ae=np.floor((arr-T0)/900).astype(int)
        ne=int(np.ceil((cr.max()+36*3600-T0)/900))+1;n=len(rows);rate=.1*n/ne;credit=0;capac=[]
        for e in range(ne):credit+=rate;c=int(credit);credit-=c;capac.append(c)
        capacities=np.array(capac);pi=[];ei=[];vv=[]
        for e in np.flatnonzero(capacities):
            kv=np.ceil((T0+(e+1)*900-cr)/900).astype(int);ok=(ae<=e)&(kv<NB)&(kv>=0);idx=np.flatnonzero(ok)
            value=.461*(V[idx]-cum[idx,kv[idx]]);keep=value>0
            pi.extend(idx[keep]);ei.extend(np.full(keep.sum(),e));vv.extend(value[keep])
        pi=np.array(pi,int);ei=np.array(ei,int);vv=np.array(vv);nv=len(vv);col=np.arange(nv)
        A=sparse.coo_matrix((np.ones(2*nv),(np.r_[pi,n+ei],np.r_[col,col])),shape=(n+ne,nv)).tocsr()
        sol=linprog(-vv,A_ub=A,b_ub=np.r_[np.ones(n),capacities],bounds=(0,1),method='highs')
        if not sol.success:raise RuntimeError(sol.message)
        if np.max(np.abs(sol.x-np.rint(sol.x)))>1e-6:raise AssertionError('Nonintegral assignment')
        val=lambda idx,kk:.461*(V[idx]-cum[idx,np.minimum(kk,NB)])
        # Align score with credited ceil bin, not the legacy unconditional floor+1.
        score=lambda idx,kk,e:val(idx,np.ceil((T0+(e+1)*900-cr[idx])/900).astype(int))
        greedy,_=simulate(score,val,ae,cr,ne,T0,.1*n,0,CFG['seed']+7)
        legacy_score=lambda idx,kk,e:val(idx,np.minimum(kk+1,NB))
        legacy_greedy,_=simulate(legacy_score,val,ae,cr,ne,T0,.1*n,0,CFG['seed']+7)
        opt=float(-sol.fun);gv=float(greedy.sum());assert gv<=opt+1e-5
        entry={'week_start':date,'n':n,'epochs':ne,'positive_edges':nv,'greedy_value':gv,'optimal_value':opt,'greedy_over_optimal':gv/opt,'legacy_greedy_value':float(legacy_greedy.sum()),'legacy_greedy_over_optimal':float(legacy_greedy.sum()/opt),
               'integrality_max_error':float(np.max(np.abs(sol.x-np.rint(sol.x)))),'constraint_violation':float(max(0,(A@sol.x-np.r_[np.ones(n),capacities]).max()))}
        out['weeks'].append(entry);save('revision_optimal.json',out);print('optimal',entry,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['effects','rolling','optimal','all']);args=parser.parse_args()
    for name,fn in [('effects',effects),('rolling',rolling),('optimal',optimal)]:
        if args.mode in [name,'all']:fn()
