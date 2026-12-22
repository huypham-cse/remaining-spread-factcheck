"""Task 2.4b: queue sensitivity to the imputed post-display paths of noted posts (12.1% of the queue).

Paths are rebuilt with the original x_effects.py functions, changing only the donor count K (10, 20, 40;
regression-corrected totals) or dropping the correction (raw donor-mean totals, K=20) or using a single donor.
Queue models are the seed-0 base models (trained on never-displayed pre-2024 posts, unaffected by imputation).
Usage: python imputation_rev.py [--jobs J]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import argparse
import numpy as np
from joblib import Parallel, delayed
from common import ART, RES, save, Timer
import x_effects as E
import x_queue as L
import queue_rev as Q
from core import CFG, PROC
from x_experiment import Panel, NB

CF = ART / "results/rerun-20261011/x_noted_cf_rerun.npz"
WORK = RES.parent / "work"; WORK.mkdir(exist_ok=True)


def build_paths():
    """Re-run the path construction of x_effects.main with K in {10, 20, 40}; same RNG stream and split."""
    rng = np.random.default_rng(CFG["seed"])
    P = Panel(); z = np.load(os.path.join(PROC, "x_panel.npz")); P.flag_h = z["flag_h"]
    logfol = np.log1p(z["followers"].astype(float)); cum = P.cum0; V = cum[:, NB].astype(float)
    U = np.where((P.group == "untreated") & (P.flag_h < 36))[0]
    flag_bin = np.where(np.isfinite(P.flag_h), np.ceil(P.flag_h * 4), 10 ** 6).astype(int)
    half = rng.random(len(U)) < 0.5; H2 = U[~half]
    F = E.fit_models(P, cum, logfol, U[half], rng)
    T_all = np.where(P.group == "treated")[0]; kT_all = np.floor(P.delay_h[T_all] * 4).astype(int)
    inside = (kT_all >= 1) & (kT_all <= NB - 1) & (flag_bin[T_all] <= kT_all)
    Ti, ki = T_all[inside], kT_all[inside]
    ref = np.load(CF); assert np.array_equal(ref["rows"], Ti)
    out = {"single_K20": ref["cf_cum_single"], "raw_total_K20": ref["cf_cum_plain"]}
    for K in (10, 20, 40):
        E.K = K  # x_effects reads the module-level donor count
        M, _ = E.match(cum, logfol, flag_bin, H2, Ti, ki, False)
        R0, _, _ = E.estimates(cum, V, M, Ti, ki, "bc", F["mu"][E.PATH_MU])
        out[f"corrected_K{K}"] = E.counterfactual_paths(cum, M, Ti, ki, R0=R0)[0].astype(np.float32)
    # self-check: K=20 reproduces the archived paths used by the paper
    out["max_abs_diff_K20_vs_archived"] = float(np.abs(out["corrected_K20"] - ref["cf_cum"]).max())
    np.savez_compressed(WORK / "cf_variants.npz", rows=Ti, k_display=ki, **{k: v for k, v in out.items() if k != "max_abs_diff_K20_vs_archived"})
    return out["max_abs_diff_K20_vs_archived"]


def replay_variant(name):
    S = dict(Q.state())  # base population (archived paths) and training rows
    v = np.load(WORK / "cf_variants.npz"); ref = dict(np.load(CF))
    cf = {"rows": ref["rows"], "k_display": ref["k_display"], "cf_cum": v[name]}
    rows, cum, *_ = L.build_population(S["P"], S["z"], cf, L.SPLIT, S["created"].max() + 1)
    assert np.array_equal(rows, S["rows"])
    S["cum"] = cum
    M = Q.fit_models(S, S["tr"], 0, Q.ALL_COLS); T = Q.tables(S, M, Q.ALL_COLS); val = Q.value_tables(cum)["remaining"]
    res = {}
    for cap in (0.02, 0.1):
        w = Q.replay(S, T, val, cap); res[str(cap)] = {p: float(w[p].sum() / w["greedy"].sum()) for p in Q.POLS}
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=3); a = ap.parse_args(); Tm = Timer()
    diff = build_paths() if not (WORK / "cf_variants.npz").exists() else None
    names = ["corrected_K10", "corrected_K20", "corrected_K40", "raw_total_K20", "single_K20"]
    res = Parallel(n_jobs=a.jobs)(delayed(replay_variant)(n) for n in names)
    save("queue_imputation.json", {"seed": 0, "rho": L.RHO_CONST, "lag_h": 0, "variants": dict(zip(names, res)),
                                   "k20_reproduction_max_abs_diff": diff, "seconds": Tm(),
                                   "note": "corrected_K20 is the paper's imputation; models fixed (never-displayed training posts)"})


if __name__ == "__main__":
    main()
