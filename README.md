# Analysis of fact-checking priorities

This repository contains analysis code, aggregate results and the [supplement (PDF)](supplement.pdf) for the comparison of final-size and remaining-spread forecasts for fact-checking priorities.

## Check the published estimates

From the repository root, run the following with Python 3.12. This check uses the standard library and the included aggregate files.

```sh
python paper/check_release.py
```

The checker compares 106 values in Tables 1–3 with the archived results and prints the nine estimates for Figure 2. Figure 1 is a hypothetical example.

| To explore | Start with |
| --- | --- |
| Weekly aggregation, table generation, simulations and model fitting | [Reproduction instructions](REPRODUCTION.md) and [expected outputs](docs/REPRODUCIBILITY.md) |
| Datasets, estimators and policy comparisons | [Data sources](DATA.md), [methods](docs/METHODS.md) and [450 queue policy values](paper/all-queue-policy-values.csv) |
| Python modules, tests and earlier runs | [Code guide](code/README.md) and [historical audits](docs/HISTORICAL-AUDITS.md) |

## Analysis files

| Analysis | Code | Aggregate results |
| --- | --- | --- |
| Displayed Community Notes, review budget and delay | [benefit_rev.py](submission/code/benefit_rev.py), [benefit_refit.py](submission/code/benefit_refit.py) | [benefit.json](submission/results/benefit.json), [benefit_refit.json](submission/results/benefit_refit.json) |
| Never-displayed X posts and false-cascade benchmarks | [x_rev.py](submission/code/x_rev.py), [cascade_rev.py](submission/code/cascade_rev.py) | [x_refit.json](submission/results/x_refit.json), [cascade_refit.json](submission/results/cascade_refit.json) |
| Queue replay | [research_queue_features_v6.py](code/research_queue_features_v6.py), [queue_rev.py](submission/code/queue_rev.py) | [summary.json](results/research-v6/queue-features/summary.json), [queue_refit.json](submission/results/queue_refit.json) |
| Archived matching and estimator checks | [x_effects.py](code/x_effects.py), [research_bridge_v5.py](code/research_bridge_v5.py) | [Archived S9.3 results](results/rerun-20261011/x_effects.json), [bridge summary](results/research-v5/bridge/summary.json) |
| Synthetic coverage checks, S10 | [acceptance_inference_v2.py](code/acceptance_inference_v2.py) | [14 designs and 2,800 simulated datasets](results/acceptance-v2/inference/simulation_summary.json) |

For Supplement S9.3, the archived 26,523-post analysis estimates **359 additional averted reposts per selected post** at a 10% budget. Its **315–404** interval resamples paired post contributions with fixed selections and denominator. See `noted_biascorr_xfit → paired → pred_remaining-pred_virality@0.1`. The donor-aware interval uses a separate method. The top-level [results/x_effects.json](results/x_effects.json) records an earlier estimator variant. The primary 27,307-post analysis uses [benefit.json](submission/results/benefit.json).

The repository excludes raw records, post-level arrays and fitted-model caches. The [reproduction instructions](REPRODUCTION.md) distinguish public checks from analyses that require those inputs and describe the remaining differences between runs.
