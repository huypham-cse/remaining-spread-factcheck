# Analysis scripts

Run the commands below from the repository root with Python 3.12. For a first check, run `python paper/check_release.py`. It reads the public aggregates and requires only the standard library.

## Which script should I use?

| Question | Start here | Inputs |
| --- | --- | --- |
| Do the reported tables match the stored results? | [check_release.py](../paper/check_release.py) | Public aggregates |
| Do the seed files give the same weekly queue summaries? | [check_release.py --weekly](../paper/check_release.py), which calls `aggregate` in [research_queue_features_v6.py](research_queue_features_v6.py) | 75 public seed files |
| How are the tables typeset? | [rebuild_tables.py](../paper/rebuild_tables.py) | Public aggregates and a new output directory |
| Can I repeat the S10 simulations? | [check_simulation.py](check_simulation.py) and [acceptance_inference_v2.py](acceptance_inference_v2.py) | Synthetic draws and the archived simulation summary |
| How are posts selected and scored? | [prep_x.py](prep_x.py), [rebuild_paths.py](../submission/code/rebuild_paths.py), [benefit_rev.py](../submission/code/benefit_rev.py) | X panel data and generated counterfactual paths |
| How is uncertainty estimated after refitting? | [benefit_refit.py](../submission/code/benefit_refit.py) | Prepared X panel and paths |
| How are the other datasets processed? | [prep_twitter.py](prep_twitter.py), [prep_weibo.py](prep_weibo.py), [cn_delays.py](cn_delays.py), [cascade_rev.py](../submission/code/cascade_rev.py) | Source archives and note timing data |
| How does the queue advance? | [x_queue.py](x_queue.py), [acceptance_queue_v2.py](acceptance_queue_v2.py), [queue_rev.py](../submission/code/queue_rev.py) | Prepared panel, paths and model scores, depending on the experiment |

For input checksums and the order of operations, see [DATA.md](../DATA.md) and [REPRODUCTION.md](../REPRODUCTION.md). The [methods guide](../docs/METHODS.md) explains how the table columns relate to these analyses.

## Tests

Install the [scientific dependencies](requirements-revision.txt) in an isolated Python environment. Then run the following from the repository root.

```sh
python -m unittest discover -s code -p "test_*.py" -v
python code/acceptance_effects_post_v2.py --self-test
```

The tests cover feature timing, matching, value calculations, queue behaviour and saved result checks. They do not train all models used in the paper.

## Historical scripts

The version suffixes identify experiments with different input snapshots. For example, `research_queue_features_v6.py` exposes the aggregation function used by the public weekly check, while its full training run requires the original workspace. The `audit_project_*`, `close_execution_audit_*` and `build_*package.py` scripts are historical utilities. They are outside the public reproduction workflow. See [Historical audits](../docs/HISTORICAL-AUDITS.md) for their scope and provenance.
