# Terminal-loss control protocol

Protocol written before any model in this control was fitted (the run's `summary.json` records the
SHA-256 of the pre-fit protocol file).

## Question

Does the rumour residual R̂ − (V̂−N) on Twitter/Weibo (primary: 6.63 and 8.68 points) come from **training on remaining spread**, or only from how the terminal forecast is converted? The current conversion is `expm1(log1p forecast) − N` without a retransformation correction, whereas the queue uses a Poisson-loss count model.

## Design (nothing else changes relative to the v6 cross-source study)

- Same 8 cells (Twitter/Weibo × matched/raw × false/all) and 3 budgets; the same 40 delay draws, reusing the saved decision ages `tau` and fold ids; 5 folds with the same `random_state`; the same 10 features and hyperparameters (max_iter 200, learning rate .08, 31 leaves, min leaf 50); 200 bootstraps per draw with exactly the v6 indices regenerated from SeedSequence.
- Reproduction checks before using results: refitting the log1p-terminal model must reproduce the saved `score_full_terminal` (max abs diff ≤ 1e-9); the 7 existing rules must reproduce their saved point and bootstrap values.
- Three new rules:
  1. `smeared_converted`: Duan smearing for the log1p-terminal model, factor = mean exp(residual) on the **training fold**; score = factor·exp(f) − 1 − N.
  2. `poisson_converted`: terminal model with `loss='poisson'` on terminal counts, same hyperparameters and seed; score = prediction − N.
  3. `poisson_remaining`: remaining model with `loss='poisson'` (target contrast under **the same loss**).
- Reported pairs (same resamples, 2.5–97.5% conditional ranges): full_remaining − smeared_converted; full_remaining − poisson_converted; poisson_remaining − poisson_converted; poisson_converted − full_terminal; smeared_converted − converted_terminal.

## Interpretation rule (fixed in advance)

- If, in both primary cells (matched-false, top 10%), full_remaining − poisson_converted **and** poisson_remaining − poisson_converted both have point estimates > 0, keep the statement that training on remaining spread adds value, with its actual ranges and a note that it holds under both losses.
- If either is ≤ 0, or the residual shrinks by more than half relative to 6.63/8.68, revise the paper: the rumour residual is then mainly a loss/conversion effect; report the new numbers and recommend a converted forecast with an appropriate loss.
- Report every cell in the supplement, including unfavourable ones; no cell selection.
- No hyperparameter change and no additional loss after seeing results.

## Outputs

`results/research-v10/terminal-loss-control/summary.json` and an execution log; no existing result is overwritten.
