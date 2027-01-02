# Verification checklist

Use the [commands in REPRODUCTION.md](../REPRODUCTION.md) from the repository root. The first check below needs only Python 3.12. For the scientific packages, install the [recorded dependencies](../code/requirements-revision.txt) in a separate environment.

| Check | Expected result | What is being checked |
| --- | --- | --- |
| `paper/check_release.py` | Table 1, 35 values. Table 2, 30. Table 3, 41. | Recomputes the printed values from saved aggregates and prints the nine Figure 2 estimates. |
| `paper/check_release.py --weekly` | 75 seed files, 25 cells | Recomputes weekly queue summaries and paired contrasts using three saved seeds per scenario. |
| `paper/rebuild_tables.py` | Four macro files, supplementary table fragments and 450 queue policy rows | Rebuilds numeric content from saved results. Historical headings and grouping may differ from the published supplement. |
| `code/check_simulation.py` | 14 matching configurations, each with 200 repetitions | Runs the synthetic S10 experiment with 399 bootstrap draws per repetition. |
| [Unit tests](../code/README.md#tests) | All tests pass | Checks implementation details, including temporal boundaries, donor eligibility and the archived revision source hash. |

The two output-generating commands require separate, previously unused destination directories. Keep the files in `results/` and `submission/results/` unchanged for comparison. Run model-fitting commands in a separate working copy.

## Investigating differences

1. Check the cohort and denominator in the [methods guide](METHODS.md). The main analysis and S9.3 use different display-time eligibility rules.
2. Compute differences from unrounded values. For example, the one-donor and Weibo contrasts round to 7.1 and 11.6 percentage points in Table 3.
3. For a source hash mismatch, compare the script bytes, including line endings, with the recorded version. The [audit notes](HISTORICAL-AUDITS.md) explain which versions the records describe.
4. For a difference in a fitted result, record the input checksums, seed, package versions, platform and thread settings. Compare the underlying paths or weekly totals before rounding. See the [documented scope of the checks](../REPRODUCTION.md#scope-of-the-checks) and [S5 tie-order comparison](../REPRODUCTION.md#follow-up-on-the-follower-stress-test-supplement-s5).

Checking the public aggregates does not by itself establish that every model can be retrained from the public files. The [data guide](../DATA.md) describes the additional inputs.
