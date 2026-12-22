"""SYNTHETIC robustness check: three diffusion families with a true, coupled intervention.

Families
  hawkes_exp : branching (Hawkes) cascade, exponential memory kernel
  hawkes_pl  : branching (Hawkes) cascade, power-law memory kernel
  ic_graph   : independent cascade with exponential transmission delays on a fixed
               scale-free graph (finite population, so saturation and overlapping paths)
Intervention at age tau with efficacy rho: every transmission that would occur after tau
succeeds with probability (1 - rho) times its untreated probability. Treated and untreated
worlds share all random numbers, so Delta_i = V_i - V_i^rho is a realised unit-level effect.

Outputs results/sim_families.json: (a) check of Lemma 1, sum(Delta) / sum(kappa * R) by
branching-ratio bin, (b) capture of prioritisation rules against the oracle on Delta.
"""
import heapq, json, os, sys
import numpy as np
from core import CFG, RES, capture, autoc, discordance

RHO_DEFAULT = 0.461
CAP = 200000


def sim_hawkes(rng, mu0, m, sampler, tau, rho):
    """Generation-wise simulation. Returns (event times untreated, kept-under-treatment flags)."""
    times, keep = [], []
    cur_t = np.array([0.0]); cur_k = np.array([True]); first = True
    total = 0
    while len(cur_t) and total < CAP:
        n_child = rng.poisson(mu0 if first else m, len(cur_t))
        first = False
        if n_child.sum() == 0:
            break
        par_t = np.repeat(cur_t, n_child); par_k = np.repeat(cur_k, n_child)
        t = par_t + sampler(rng, len(par_t))
        k = par_k & ((t <= tau) | (rng.random(len(t)) < 1 - rho))
        times.append(t); keep.append(k); total += len(t)
        cur_t, cur_k = t, k
    if not times:
        return np.zeros(0), np.zeros(0, bool)
    return np.concatenate(times), np.concatenate(keep)


def make_graph(n, deg, rng):
    """Directed scale-free-ish graph: out-neighbours chosen by preferential weights."""
    w = rng.pareto(1.5, n) + 1.0
    p = w / w.sum()
    out_deg = np.minimum(rng.poisson(deg, n) + 1, n - 1)
    idx = np.concatenate([[0], np.cumsum(out_deg)])
    nbr = rng.choice(n, idx[-1], p=p)
    return idx, nbr, w


def sim_ic(rng, G, mu0, p, rate, tau, rho):
    """Continuous-time IC. The root post reaches Poisson(mu0) audience nodes directly; from
    there each edge transmits with probability p after an exponential delay. Every random
    number (one uniform and one delay per root contact and per edge) is shared by both worlds."""
    idx, nbr, w = G
    k0 = rng.poisson(mu0)
    root_nodes = rng.choice(len(w), k0, p=w / w.sum())
    root_t = rng.exponential(1.0 / rate, k0); root_u = rng.random(k0)
    U, D = {}, {}

    def run(treated):
        act, heap, done = {}, [], set()
        for v, t, u in zip(root_nodes, root_t, root_u):
            if treated and t > tau and u >= 1 - rho:
                continue
            if v not in act or t < act[v]:
                act[v] = t; heapq.heappush(heap, (t, v))
        while heap:
            t, v = heapq.heappop(heap)
            if v in done or act[v] < t:
                continue
            done.add(v)
            for e in range(idx[v], idx[v + 1]):
                if e not in U:
                    U[e] = rng.random(); D[e] = rng.exponential(1.0 / rate)
                tt = t + D[e]
                thr = p * (1 - rho) if (treated and tt > tau) else p
                if U[e] < thr:
                    x = nbr[e]
                    if x not in done and (x not in act or tt < act[x]):
                        act[x] = tt; heapq.heappush(heap, (tt, x))
        return np.sort(np.array(list(act.values())))

    return run(False), run(True)


def run_family(fam, n_casc, rho, delay_ratio, seed):
    rng = np.random.default_rng(seed)
    pool = np.load(os.path.join(RES, "cn_delays.npz"))["delay_min"]
    pool = pool / np.median(pool)  # unit-median delay shape taken from the real distribution
    rows = []
    G = make_graph(5000, 8, rng) if fam == "ic_graph" else None
    for i in range(n_casc):
        m = rng.uniform(0.3, 0.9)
        mu0 = rng.lognormal(np.log(30), 1.0)
        half = rng.lognormal(0.0, 0.8)  # per-cascade time constant (arbitrary units)
        tau = rng.choice(pool) * delay_ratio  # median delay = delay_ratio median time constants
        if fam == "hawkes_exp":
            beta = np.log(2) / half
            t, k = sim_hawkes(rng, mu0, m, lambda r, n: r.exponential(1 / beta, n), tau, rho)
            V, Vr = len(t), int(k.sum()); N = int((t <= tau).sum()); vel = int(((t <= tau) & (t > tau - half)).sum())
        elif fam == "hawkes_pl":
            c, g = half, 1.0  # Lomax kernel, survival (1 + t/c)^-g, median = c
            t, k = sim_hawkes(rng, mu0, m, lambda r, n: c * (r.random(n) ** (-1 / g) - 1), tau, rho)
            V, Vr = len(t), int(k.sum()); N = int((t <= tau).sum()); vel = int(((t <= tau) & (t > tau - half)).sum())
        else:
            p = m / 9.0  # mean out-degree is 9, so m is the nominal branching ratio
            t0, t1 = sim_ic(rng, G, mu0, p, np.log(2) / half, tau, rho)
            V, Vr = len(t0), len(t1); N = int((t0 <= tau).sum()); vel = int(((t0 <= tau) & (t0 > tau - half)).sum())
        rows.append((m, tau / half, V, N, V - N, V - Vr, vel))
    A = np.array(rows, float)
    m, z, V, N, R, D, vel = A.T
    kap = rho / (1 - (1 - rho) * m)
    res = {"family": fam, "n": n_casc, "rho": rho, "delay_ratio": delay_ratio,
           "mean_V": float(V.mean()), "share_spread_remaining": float(R.sum() / max(V.sum(), 1)),
           "lemma_ratio_overall": float(D.sum() / max((kap * R).sum(), 1e-9)), "lemma_ratio_by_m": []}
    brng = np.random.default_rng(seed + 1)
    for lo, hi in [(0.3, 0.5), (0.5, 0.7), (0.7, 0.9)]:
        s = np.where((m >= lo) & (m < hi))[0]
        bs = []
        for b in range(500):
            j = brng.choice(s, len(s)); bs.append(D[j].sum() / max((kap[j] * R[j]).sum(), 1e-9))
        res["lemma_ratio_by_m"].append({"m_lo": lo, "m_hi": hi, "ratio": float(D[s].sum() / max((kap[s] * R[s]).sum(), 1e-9)),
                                         "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                                         "naive_ratio_rhoR": float(D[s].sum() / max((rho * R[s]).sum(), 1e-9))})
    rules = {"random": brng.random(len(V)), "size_so_far": N, "oracle_virality": V, "velocity": vel,
             "oracle_remaining": R, "kappa_times_remaining": kap * R}
    res["rules"] = {}
    for r, s in rules.items():
        pt = capture(s, D, 0.1, brng); bs = []
        for b in range(300):
            j = brng.choice(len(V), len(V)); bs.append(capture(s[j], D[j], 0.1, brng))
        res["rules"][r] = {"capture@0.1": float(pt), "lo": float(np.nanpercentile(bs, 2.5)), "hi": float(np.nanpercentile(bs, 97.5))}
    sub = brng.choice(len(V), min(2000, len(V)), replace=False)
    res["inversion_rate_V_vs_Delta"] = discordance(V[sub], D[sub])[0]
    return res


def main():
    out = []
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    for fam in ["hawkes_exp", "hawkes_pl", "ic_graph"]:
        for ratio in [1.0, 3.0]:
            for rho in [0.461, 0.62]:
                if rho != RHO_DEFAULT and ratio != 3.0:
                    continue
                r = run_family(fam, n, rho, ratio, CFG["seed"])
                out.append(r); print(json.dumps(r)[:600], flush=True)
    json.dump(out, open(os.path.join(RES, "sim_families.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
