"""Build the three displayed-note paths from prep_x.py output, without the legacy robustness runs."""
import argparse
from pathlib import Path

import numpy as np
from common import ART
import x_effects as effects
from core import CFG, PROC
from x_experiment import NB, Panel


def rebuild(destination):
    panel = Panel()
    with np.load(Path(PROC) / "x_panel.npz") as data:
        panel.flag_h = data["flag_h"]
        log_followers = np.log1p(data["followers"].astype(float))
    flag = np.where(np.isfinite(panel.flag_h), np.ceil(panel.flag_h * 4), 10**6).astype(int)
    pool = np.flatnonzero((panel.group == "untreated") & (panel.flag_h < 36))
    rng = np.random.default_rng(CFG["seed"])
    train = rng.random(len(pool)) < 0.5
    counts = panel.cum0
    fits = effects.fit_models(panel, counts, log_followers, pool[train], rng)
    rows = np.flatnonzero(panel.group == "treated")
    bins = np.floor(panel.delay_h[rows] * 4).astype(int)
    eligible = (bins >= 1) & (bins < NB) & (flag[rows] <= bins)
    rows, bins = rows[eligible], bins[eligible]
    print("Display bins 1–7, 8–132, 133–143:", np.histogram(bins, [1, 8, 133, 144])[0], flush=True)
    plain, _ = effects.match(counts, log_followers, flag, pool, rows, bins, False)
    held, _ = effects.match(counts, log_followers, flag, pool[~train], rows, bins, False)
    remaining, _, _ = effects.estimates(
        counts, panel.V, held, rows, bins, "bc", fits["mu"]["gbm_xfit"]
    )
    path = effects.counterfactual_paths
    corrected = path(counts, held, rows, bins, R0=remaining)[0]
    mean = path(counts, plain, rows, bins)[0]
    single = path(counts, held, rows, bins, single_rng=np.random.default_rng(CFG["seed"] + 23))[0]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output:
        np.savez_compressed(
            output, rows=rows, k_display=bins, path_mu="gbm_xfit",
            cf_cum=corrected.astype(np.float32), cf_cum_plain=mean.astype(np.float32),
            cf_cum_single=single.astype(np.float32)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ART / "results/rerun-20261011/x_noted_cf_rerun.npz")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Choose a new path with --output.")
    rebuild(args.output)
