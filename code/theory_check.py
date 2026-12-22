"""Numerical checks of Lemma 1, Proposition 2 and Theorem 3 (SYNTHETIC)."""
import json, os
import numpy as np
from scipy.stats import norm, kendalltau
from core import CFG, RES
from simulate_families import sim_hawkes


def check_prop2(rng):
    """Mean uplift of two cascade types against kappa * Vbar * exp(-theta tau); crossover tau*."""
    rho = 0.461
    types = {"i": dict(mu0=60.0, m=0.5, beta=1.0), "j": dict(mu0=10.0, m=0.8, beta=0.5)}
    out = {"rho": rho, "types": types, "grid": []}
    th = {k: v["beta"] * (1 - v["m"]) for k, v in types.items()}
    vb = {k: v["mu0"] / (1 - v["m"]) for k, v in types.items()}
    kap = {k: rho / (1 - (1 - rho) * v["m"]) for k, v in types.items()}
    # general crossover of Proposition 2(c) with the ln(kappa_j/kappa_i) term (the two types have
    # different branching ratios, so the common-kappa special case does not apply here)
    out["tau_star"] = float((np.log(vb["i"] / vb["j"]) + np.log(kap["i"] / kap["j"])) / (th["i"] - th["j"]))
    for tau in [0.5, 1.0, 2.0, 3.0, 4.0, 6.0]:
        row = {"tau": tau}
        for k, v in types.items():
            d, r, n = [], [], 4000
            for _ in range(n):
                t, keep = sim_hawkes(rng, v["mu0"], v["m"], lambda g, s: g.exponential(1 / v["beta"], s), tau, rho)
                d.append(len(t) - keep.sum()); r.append((t > tau).sum())
            d, r = np.array(d, float), np.array(r, float)
            row[k] = {"sim_uplift": float(d.mean()), "se": float(d.std() / np.sqrt(n)),
                      "theory_uplift": float(kap[k] * vb[k] * np.exp(-th[k] * tau)),
                      "sim_remaining": float(r.mean()), "theory_remaining": float(vb[k] * np.exp(-th[k] * tau))}
        out["grid"].append(row)
    return out


def check_thm3(rng):
    out = []
    n = 2_000_000
    for s_l, s_d, c in [(1.0, 0.5, 0.0), (1.0, 1.0, 0.0), (1.0, 2.0, 0.0), (1.0, 1.5, 0.5), (1.0, 2.0, 0.8), (0.75, 1.5, 0.3)]:
        z = rng.standard_normal((n, 2))
        l = s_l * z[:, 0]
        d = s_d * (c * z[:, 0] + np.sqrt(1 - c * c) * z[:, 1])
        x = l - d
        s_x = np.sqrt(s_l ** 2 + s_d ** 2 - 2 * c * s_l * s_d)
        r = (s_l - c * s_d) / s_x
        row = {"sd_l": s_l, "sd_d": s_d, "corr_ld": c, "r": float(r), "sd_logDelta": float(s_x)}
        sub = rng.choice(n, 4000, replace=False)
        row["inversion_theory"] = float(0.5 - np.arcsin(r) / np.pi)
        row["inversion_mc"] = float((1 - kendalltau(l[sub], x[sub]).statistic) / 2)
        for q in [0.05, 0.1, 0.2]:
            zq = norm.ppf(1 - q); k = int(q * n)
            D = np.exp(x)
            top_v = D[np.argpartition(-l, k)[:k]].sum(); top_o = D[np.argpartition(-x, k)[:k]].sum()
            low_v = D[np.argpartition(l, k)[:k]].sum()
            row[f"capture_theory@{q}"] = float(norm.cdf(r * s_x - zq) / norm.cdf(s_x - zq))
            row[f"capture_mc@{q}"] = float(top_v / top_o)
            row[f"bound_theory@{q}"] = float(norm.cdf(abs(r) * s_x - zq) / norm.cdf(s_x - zq))
            row[f"best_tail_mc@{q}"] = float(max(top_v, low_v) / top_o)
        out.append(row)
    return out


def main():
    rng = np.random.default_rng(CFG["seed"])
    res = {"prop2": check_prop2(rng), "thm3": check_thm3(rng)}
    json.dump(res, open(os.path.join(RES, "theory_check.json"), "w"), indent=1)
    for g in res["prop2"]["grid"]:
        print(g["tau"], {k: (round(g[k]["sim_uplift"], 2), round(g[k]["theory_uplift"], 2)) for k in "ij"})
    print("tau*", res["prop2"]["tau_star"])
    for r in res["thm3"]:
        print({k: round(v, 3) for k, v in r.items()})


if __name__ == "__main__":
    main()
