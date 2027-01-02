# Historical audits

The repository preserves outputs from several stages of the study. The [public checks](../REPRODUCTION.md) use the published aggregates. Historical records describe what was checked at the time of each run.

## How to read the records

- **S5 queue replay.** The [initial comparison](../results/acceptance-v2/queue/reproduction.json) retains its 50 failed comparisons. A [subsequent replay](../REPRODUCTION.md#follow-up-on-the-follower-stress-test-supplement-s5) reproduced all 125 comparisons in scenario F by changing how tied follower counts were ordered. The constant-effect cells used in the main tables were separate.
- **Numerical verification.** The [bridge and stress record](../results/research-v5/bridge-stress-verification.json) and [recovery record](../results/research-v5/recovery/verification.json) document internal checks. The same research workflow performed the analyses and the replays. These records provide no evidence of independent replication. The numerical values are preserved. Future recovery reports identify the verification type and set `independent_review` to `false`.
- **Workspace inventory.** The v5 inventory and the v5, v6, v7 and v9 closure scripts recorded local files and protocols. They require the original project layout and baseline manifests. Internal planning assessments in those snapshots refer to earlier drafts. They do not describe the conference decision. The public checkout stops before scanning for workspace files.

## Source identity

Historical manifests use a generic name for the original workspace directory. Their recorded checksums refer to the original files. When running a historical script outside the release layout, set `FACTCHECK_ARTIFACT_ROOT` to the original artifact directory.

Some scripts include their own bytes in a run manifest. Even a help-text change can therefore produce a different signature. Use the source matching the manifest for an exact historical check, and keep new runs in separate directories. Never substitute a new checksum for the recorded one.

The [revision diagnostics](../code/revision_analysis.py) use LF line endings to match the SHA-256 recorded in the three archived revision outputs. The [queue stress](../code/research_queue_stress_v5.py), [queue features](../code/research_queue_features_v6.py) and [matching](../code/x_effects.py) sources retain their archived implementations.
