# Interpreting the results

The [supplement](../supplement.pdf) defines the estimators and experimental settings. This guide identifies which quantities to compare when checking the published numbers.

## Displayed notes

The main analysis covers 27,307 X posts. At the observed display time, a post has already accumulated **N** reposts. The total at 36 hours without a displayed note is **V**, and the remaining spread is **V − N**. The study compares ranking by a forecast of V, subtracting N from that forecast, and predicting remaining spread directly.

For Table 1, the value of a selection is its estimated averted reposts divided by the best attainable total at the same budget. Table 3 reports the difference between the remaining-spread and final-size scores in **percentage points**. Calculate the difference before rounding. The relative improvement divides that difference by the final-size score. The fraction recovered by subtraction divides the gain from subtracting N by the full difference between the two forecasts.

The [main estimates](../submission/results/benefit.json) and [refit summaries](../submission/results/benefit_refit.json) answer different questions. The first analysis resamples posts with fixed scores. The second refits the ranking models conditional on the counterfactual paths. S9.3 uses a separate [26,523-post panel](../results/rerun-20261011/x_effects.json).

## Other datasets and the queue

The never-displayed X benchmark and the matched Twitter and Weibo benchmarks use observed remaining spread. The latter two adjust the time horizon and the recent-activity window to each dataset. See the [cross-source protocol](protocols/CROSS-SOURCE-PROTOCOL.md).

In the queue, capacity is a share of arrivals. Each review receives credit for a fraction of the spread remaining after the specified service lag. The reference value is the aligned greedy rule for that same scenario. Compare rules within a column. Static selections and queue replays have different denominators.

The Table 3 queue point uses three seeds. The refit range uses the seed-0 protocol. The Poisson conversion in Table 2 uses a separately fitted model. See the [queue protocol](protocols/QUEUE-PROTOCOL.md) and the [S5 follow-up](../REPRODUCTION.md#follow-up-on-the-follower-stress-test-supplement-s5).
