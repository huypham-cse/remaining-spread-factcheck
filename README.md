# When Do Popularity Forecasts Misrank Fact-Checking Priorities? Evidence from Community Notes

**WSDM 2027 · Short Paper**

This repository contains analysis code, aggregate results and the [supplement (PDF)](supplement.pdf) for the comparison of final-size and remaining-spread forecasts for fact-checking priorities.

## Analysis files

| Analysis | Code | Aggregate results |
| --- | --- | --- |
| Displayed Community Notes, review budget and delay | [benefit_rev.py](submission/code/benefit_rev.py), [benefit_refit.py](submission/code/benefit_refit.py) | [benefit.json](submission/results/benefit.json), [benefit_refit.json](submission/results/benefit_refit.json) |
| Never-displayed X posts and false-cascade benchmarks | [x_rev.py](submission/code/x_rev.py), [cascade_rev.py](submission/code/cascade_rev.py) | [x_refit.json](submission/results/x_refit.json), [cascade_refit.json](submission/results/cascade_refit.json) |
| Queue replay | [research_queue_features_v6.py](code/research_queue_features_v6.py), [queue_rev.py](submission/code/queue_rev.py) | [summary.json](results/research-v6/queue-features/summary.json), [queue_refit.json](submission/results/queue_refit.json) |
| Archived matching and estimator checks | [x_effects.py](code/x_effects.py), [research_bridge_v5.py](code/research_bridge_v5.py) | [Archived S9.3 results](results/rerun-20261011/x_effects.json), [bridge summary](results/research-v5/bridge/summary.json) |

For Supplement S9.3, the archived file reports that remaining-spread prediction gains **359 estimated averted reposts per selected post** over final-size prediction at the 10% budget, with a bootstrap interval of **315–404**. The result is in the entry noted_biascorr_xfit → paired → pred_remaining-pred_virality@0.1. The top-level [results/x_effects.json](results/x_effects.json) records an earlier estimator variant.

See [DATA.md](DATA.md) for data sources and preprocessing. The scripts use Python 3.12. The earlier benchmark environment is documented in [requirements-revision.txt](code/requirements-revision.txt). Rerunning analyses requires the permitted inputs and locally generated intermediate files. Raw records, per-post arrays and fitted-model caches are excluded.

The aggregate files retain the layouts used by the analysis scripts. Some archived audit scripts depend on local inputs and protocol files from the original runs. The archived runs and current analyses remain distinguishable by their paths and recorded settings.
