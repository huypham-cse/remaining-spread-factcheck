# Reproducing the results

See the [code guide](code/README.md) for the role of each script and the [verification checklist](docs/REPRODUCIBILITY.md) for expected outputs and troubleshooting. The [historical audit notes](docs/HISTORICAL-AUDITS.md) describe the original workspace and archived verification records.

## From released aggregates

Run these commands at the repository root with Python 3.12. The first uses the standard library. The weekly check and formatters also need the scientific Python dependencies in [code/requirements-revision.txt](code/requirements-revision.txt).

```sh
python paper/check_release.py
python paper/check_release.py --weekly
python paper/rebuild_tables.py ../factcheck-tables
python code/check_simulation.py ../factcheck-simulation
```

The checker computes the shares, differences and interval endpoints in Tables 1–3 directly from the saved results, then compares their rounded values with the printed cells. It also prints the nine estimates for Figure 2. Figure 1 is a hypothetical illustration. The weekly option recomputes the 25 queue cells from 75 seed files, including paired comparisons. This step does not train models.

The simulation command runs the S10 synthetic study in a new directory and compares all 14 results to the archive. It checks the original script hash after normalizing line endings. It calls the scenario functions directly, so it does not require or validate the external protocol file.

The formatter needs a new output directory. It copies the aggregate inputs there, runs the historical formatters and produces the four sets of LaTeX macros under `submission/paper/`, supplement table fragments in both paper directories, and [all 450 queue policy rows](paper/all-queue-policy-values.csv). Historical captions, section numbers and table groupings can differ from the typeset version. Use [supplement.pdf](supplement.pdf) for the text and [check_release.py](paper/check_release.py) for current main-table column definitions. The generated input hash map covers only files read by `prepare_tables.py`.

## From data

Use a separate working copy for these commands. The analysis scripts write to the results directories. Follow [DATA.md](DATA.md) to obtain the required inputs, verify their checksums, and extract Twitter15/16 under `data/raw/rumor_detection_acl2017`. The Weibo reader takes `data/raw/rumdect_weibo.zip` directly. The raw inputs and post-level counterfactual paths are excluded from this repository.

```sh
python code/prep_x.py
python code/prep_twitter.py
python code/prep_weibo.py
python code/cn_delays.py
python submission/code/rebuild_paths.py
python submission/code/benefit_rev.py --n-boot 1000
python submission/code/benefit_rev.py --path cf_cum_plain --n-boot 300
python submission/code/benefit_rev.py --path cf_cum_single --n-boot 300
python submission/code/benefit_refit.py refit --n-boot 300 --jobs 5
python submission/code/benefit_refit.py temporal
python submission/code/benefit_value_check.py
python submission/code/cascade_rev.py clocks --n-draws 40 --jobs 6
python submission/code/queue_rev.py observed
```

The path builder refuses to overwrite an existing cache. Use the default output location in a clean copy for the downstream commands. Limit OMP, OpenBLAS and MKL to one thread per worker. Record your platform, package versions, seeds and elapsed times. Compare numbers before rounding and exclude elapsed time from comparisons.

### Scope of the checks

- For S1–S2, the original path cache reproduced the three sets of rule values, the temporal split, the value diagnostic and all 300 ranking-model refits. Refits resample the training and evaluation posts conditional on the paths.
- Rebuilding paths from the same raw inputs retained the same 27,307 row indices and display bins. The corrected, plain and single-donor paths differed from the archived cache on 31, 24 and 28 rows respectively. Maximum absolute differences were 0.107, 0.300 and 5 reposts. The cause has not been isolated. Re-scoring the rebuilt paths preserved the reported ranking values and Figure 2 at print precision. Averted shares, some medians and correlations differed at higher precision. The full refit run used the archived paths.
- The 40-draw clock study (S6.2) and observed-path queue replay (S6.8) reproduced the saved numerical results. The latter uses all 91,848 posts with no imputed suffix. Of those, 89,005 never displayed a note and 2,843 first displayed one at or after 36 hours. The separate 12,697 imputed paths bring the total to 104,545.
- The 14 synthetic configurations in S10 reproduced the [archived results](results/acceptance-v2/inference/simulation_summary.json) with 200 repetitions and 399 bootstrap draws each. The historical runner expects the original project layout and protocol file. Its binding records hashes for both script and protocol. This simulation tests interval coverage under specified data-generating processes.
- Other studies include checks against saved aggregates. The GRU, the full series of auxiliary refits, all S4 model fits, legacy matching, stress tests and historical timings have not all been independently re-executed. Some historical runners require external protocol files, intermediate arrays or model snapshots.

### Follow-up on the follower stress test (Supplement S5)

Supplement S5 reports the [initial replay](results/acceptance-v2/queue/reproduction.json), in which 50 of 125 checks for scenario F exceeded the original tolerances. These comparisons covered ten fixed rules at five capacity levels. The queue results in Tables 2 and 3 use a constant effect of 0.461 and do not depend on F.

In F, the assumed effect depends on follower rank, computed as `np.argsort(np.argsort(followers))`. Equal follower counts can receive different ranks. We replayed F using the same post order, counterfactual paths and cached model scores for seeds 0, 1 and 2. The default sort on our AMD64 machine (NumPy 2.5.3) reproduced all 50 discrepancies. We then set `NPY_DISABLE_CPU_FEATURES=X86_V3` before importing NumPy in a separate process used only to compute follower ranks. All 80,937 rank changes occurred within groups of posts with equal follower counts.

**All 125 checks for F passed under the original tolerances** with the alternative ordering. The largest absolute difference from the archive in any weekly value was 2.33 × 10⁻¹⁰. Changing the order within ties was sufficient to reproduce the archived results. The exact environment of the historical run remains unknown. We retain the original audit record and the local F results reported in S5. Repeating this comparison requires the original post-level inputs and cached scores, which are outside the public release.

### Reading the estimates

- The 36-hour horizon and one-hour activity window apply to X. The S4 matched horizons for Twitter and Weibo are 358.049 and 2500.026 minutes, with 9.946- and 69.445-minute windows. The matched benchmark uses stable source-ID ties. The displayed-note analysis uses a shared random permutation. The Weibo parser maps label 1 (rumour) to the common analysis category called false.
- On displayed notes, same-forecast subtraction recovers 96% overall at the 10% budget. The estimate is 12.4% in the 0–3 h bin and 23.0% from 24 h onward. The delay trend has a small reversal between 3–6 and 6–9 h. The early bin has only 625 observations and a wide interval.
- Table 3 combines benchmark point estimates with refit sensitivity ranges. The three-seed queue point is 9.0321 percentage points. The seed-0 refit analysis in S6.1 has an unresampled point of 8.88 and gives the 8.1–9.7 interval. At 10% queue capacity the Poisson conversion recovers 94.27% from the unrounded three-seed estimates. The 96% queue value in S6.6 uses a different protocol.
- The archived S9.3 panel uses bins 8–132. The broader S1 eligibility adds 62 posts in bins 1–7 and 722 in bins 133–143. The S9.3 interval 315–404 uses paired post resampling with fixed selections. The donor-aware interval 315–411 comes from a different calculation in the same file.
