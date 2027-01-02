"""Read-only numerical replay, original-feature parity and seal audit for R2."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[key] = '1'
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
from x_experiment import Panel
from x_effects import match_features

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'artifact/results/research-v5/recovery'
WORK = ROOT/'artifact/work/research-v5/recovery'


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def original_features(counts, followers, verified, rows, ages):
    cc = counts[rows]
    old = Panel.__new__(Panel)
    old.cum0 = np.column_stack([np.zeros(len(rows), np.int64), np.cumsum(cc, axis=1, dtype=np.int64)])
    last = np.where(cc>0, np.arange(1, 145)[None, :], 0)
    old.lastnz0 = np.column_stack([np.zeros(len(rows), int), np.maximum.accumulate(last, axis=1)])
    old.logfol = np.log1p(followers[rows].astype(float)); old.verified = verified[rows].astype(float)
    local = np.arange(len(rows))
    x, n, vel, y = old.at(local, ages)
    mm = match_features(old.cum0, local, ages, old.logfol)
    return x, mm, vel, y


def weights(score, q):
    k = round(q*len(score)); a = np.zeros(len(score)); a[np.argsort(-score, kind='stable')[:k]] = 1
    return a/k


def main():
    binding = json.loads((OUT/'binding.json').read_text())
    checks = []
    for p, h in binding['sources'].items():
        assert digest(Path(p)) == h; checks.append('bound source/input '+p)
    z = np.load(ROOT/'artifact/data/processed/x_panel.npz')
    counts, ids, dates, flags = z['counts'], z['ids'], z['created_s'], z['flag_h']
    followers, verified = z['followers'], z['verified']
    flag = np.where(np.isfinite(flags), np.ceil(flags*4), 1000000).astype(int)
    maximum_relative_error = 0.
    rules = ('full_history', 'age_velocity', 'velocity', 'velocity_horizon')
    pairs = (('full_history', 'velocity'), ('full_history', 'age_velocity'), ('age_velocity', 'velocity'), ('full_history', 'velocity_horizon'))
    from research_recovery_v5 import split_roles, ids_hash
    order = np.argsort(ids, kind='stable')
    pool = order[((z['group'][order]=='untreated') & np.isfinite(flags[order]) & (flags[order]>=0) & (np.maximum(1, flag[order])<=143))]
    scenes = ('null', 'constant', 'acceleration', 'deceleration')
    for si, seed in enumerate((20261130, 20261131, 20261132)):
        so, sw = OUT/str(seed), WORK/str(seed)
        role = split_roles(pool, seed)
        manifest = json.loads((so/'roles-before-fit.json').read_text())
        for name, rr in role.items(): assert ids_hash(ids[rr]) == manifest['roles'][name]['ids_sha256']
        bundle = pickle.loads((sw/'models.pkl').read_bytes())
        assert (so/'roles-before-fit.json').stat().st_mtime_ns <= (sw/'models.pkl').stat().st_mtime_ns
        assert (so/'Q-prediction-seal.json').stat().st_mtime_ns <= (so/'E-prediction-seal.json').stat().st_mtime_ns <= (so/'Q-summary.json').stat().st_mtime_ns <= (so/'E-summary.json').stat().st_mtime_ns
        checks.append(str(seed)+' fit/role/seal/Q-before-E chronology')
        for tag in ('Q', 'E'):
            seal = json.loads((so/(tag+'-prediction-seal.json')).read_text())
            assert digest(sw/(tag+'-sealed.npz')) == seal['prediction_sha256']
            pp = dict(np.load(sw/(tag+'-sealed.npz')))
            assert not any('y0' in key.lower() for key in pp)
            rr, aa, keep, mm = pp['rows_all'], pp['ages_all'], pp['retained_indices'], pp['matches']
            assert np.all(np.diff(ids[rr])>0) and np.all((aa>=8)&(aa<=132))
            assert np.all(np.isin(rr, role[tag])) and np.all(np.isin(mm, role['D']))
            assert np.all(flag[rr]<=aa) and np.all(flag[mm]<=aa[keep,None])
            assert np.all(np.abs(dates[mm]-dates[rr[keep],None])<=28*86400)
            assert not np.any(mm==rr[keep,None])
            x, mf, vel, y0 = original_features(counts, followers, verified, rr, aa)
            sc = {'full_history': bundle['ranking']['full_history'].predict(x), 'age_velocity': bundle['ranking']['age_velocity'].predict(x[:,[1,3]]),
                  'velocity': vel, 'velocity_horizon': vel*(36-aa/4.)}
            for name in sc: np.testing.assert_allclose(sc[name], pp['score_'+name], rtol=0, atol=0)
            r = json.loads((so/(tag+'-summary.json')).read_text())
            y, rx, rm, age = y0[keep], x[keep], mf[keep], aa[keep]
            for family in ('plain', 'log_gbm', 'linear', 'poisson'):
                if family == 'plain': mt = np.zeros(len(keep))
                else:
                    f = bundle['correction'][family]
                    if 'failure' in f: continue
                    mt = f['model'].predict(np.column_stack([rm, np.log(age/4.)]) if family=='linear' else rx)
                    if family!='poisson': mt = np.expm1(mt)*f['smear']
                np.testing.assert_allclose(mt, pp['mt_'+family], rtol=0, atol=0)
                pred = mt+pp['residual_'+family].mean(1); bias = pred-y
                if not np.isfinite(pred).all(): continue
                expected = r['families'][family]['counterfactual_calibration']['rmse']
                np.testing.assert_allclose(np.sqrt(np.mean(bias*bias)), expected, rtol=1e-12)
                for q in (.05,.1,.2):
                    ww = {rule: weights(sc[rule][keep], q) for rule in rules}
                    for ref, other in pairs:
                        w = ww[ref]-ww[other]
                        for scene in scenes:
                            zacc = pp['z_all'][keep]
                            rho = np.zeros(len(y)) if scene=='null' else (np.full(len(y),.461) if scene=='constant' else .1+.6/(1+np.exp(-zacc if scene=='acceleration' else zacc)))
                            tau = rho*y
                            truth, estimate = float(w@tau), float(w@(tau+bias))
                            got = r['families'][family]['scenarios'][scene]['budgets'][str(q)][ref+'-'+other]
                            for val, name in ((truth,'true_D'),(estimate,'estimated_D'),(float(w@bias),'construction_bias')):
                                err = abs(val-got[name])/max(1.,abs(val),abs(got[name])); maximum_relative_error = max(maximum_relative_error, err)
                                assert err < 1e-8
                # Independently reconstitute permitted donor outcomes at a deterministic target subset.
                ix = np.arange(0,len(keep),max(1,len(keep)//31))
                dr = mm[ix].ravel(); da = np.repeat(age[ix],20)
                dx, dm, _, dy = original_features(counts,followers,verified,dr,da)
                if family == 'plain': md = np.zeros(len(dr))
                else:
                    md = f['model'].predict(np.column_stack([dm,np.log(da/4.)]) if family=='linear' else dx)
                    if family!='poisson': md = np.expm1(md)*f['smear']
                np.testing.assert_allclose((dy-md).reshape(len(ix),20),pp['residual_'+family][ix],rtol=1e-12,atol=1e-8)
            checks.append(str(seed)+' '+tag+' roles/support/scores/calibration/all4scenario-points/donor-subset')
            if tag!='E': continue
            ortho = json.loads((so/'orthogonal-whole-E.json').read_text())
            columns = []; keys = []
            for q in (.05,.1,.2):
                ww = {name:weights(sc[name],q) for name in rules}
                for ref,other in pairs:columns.append(ww[ref]-ww[other]);keys.append((str(q),ref+'-'+other))
            wm = np.column_stack(columns)
            for pj, profile in enumerate(('randomized','prefix_selected')):
                prop=pp['e_'+profile]; aa_rep=np.random.default_rng(20261230+100*si+pj).random((200,len(rr)))<prop
                for scene in scenes[:3]:
                    f=bundle['orthogonal'][profile][scene]
                    if 'failure' in f:continue
                    m0,m1=f['m0'].predict(x),f['m1'].predict(x)
                    np.testing.assert_allclose(m0,pp[profile+'_'+scene+'_m0'],rtol=0,atol=0)
                    np.testing.assert_allclose(m1,pp[profile+'_'+scene+'_m1'],rtol=0,atol=0)
                    zacc=pp['z_all'];rho=np.zeros(len(rr)) if scene=='null' else (np.full(len(rr),.461) if scene=='constant' else .1+.6/(1+np.exp(-zacc)))
                    y1=(1-rho)*y0;truth=(rho*y0)@wm
                    vals={'IPW':[],'AIPW':[]}
                    for at in aa_rep:
                        obs=np.where(at,y1,y0)
                        gamma=(~at)*obs/(1-prop)-at*obs/prop
                        augmented=m0-m1+(~at)*(obs-m0)/(1-prop)-at*(obs-m1)/prop
                        vals['IPW'].append(gamma@wm);vals['AIPW'].append(augmented@wm)
                    for method,array in vals.items():
                        array=np.asarray(array)
                        for j,(q,pair) in enumerate(keys):
                            got=ortho['profiles'][profile]['scenarios'][scene]['budgets'][q][pair][method]
                            stats={'true_D':truth[j],'mean_bias':np.mean(array[:,j]-truth[j]),'MC_SE_mean_bias':np.std(array[:,j],ddof=1)/np.sqrt(200),'rmse':np.sqrt(np.mean((array[:,j]-truth[j])**2))}
                            for name,val in stats.items():
                                err=abs(val-got[name])/max(1.,abs(val),abs(got[name]));maximum_relative_error=max(maximum_relative_error,err);assert err<1e-8
                    checks.append(str(seed)+' '+profile+' '+scene+' whole-E allbudgets IPW/AIPW200draw replay')
    value={'passed':True,'checks_n':len(checks),'checks':checks,'maximum_relative_numeric_discrepancy':maximum_relative_error,
           'new_fits':0,'verification_type':'internal_numerical_replay','independent_review':False,
           'scope':'all points/rank scores/target forecasts, donor subset and all orthogonal MC summaries replayed; no coverage theorem'}
    path=OUT/'verification.json'
    if path.exists(): raise RuntimeError('Preserve earlier verification')
    path.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps({k:v for k,v in value.items() if k!='checks'},indent=2))


if __name__=='__main__':main()
