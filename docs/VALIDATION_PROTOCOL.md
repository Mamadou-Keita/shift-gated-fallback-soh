# Frozen-method validation protocol (pre-registered)

Written and committed **before** any validation data were extracted or any model was run. The method,
its code and its parameters are those of the paper's repository at the commit that adds this file; none
is changed afterwards. Every result is reported, whatever its outcome.

## Data

Stanford_2 (BatteryLife processed release; Joule 2024): 181 pouch cells, LiNi0.5Mn0.3Co0.2O2 / graphite,
Q_nom = 0.24 Ah, all cycled at 30 °C with the same 1C charge. Never used in the design of the method.
(Disclosure added after the runs, without changing anything else in this file: Stanford_2 was used on
29–31 October 2026, before the design of the method started, in earlier identifiability experiments of the
authors that contain no score, gate, fallback or envelope.)
Stanford (41 cells) is not used: 38 of its cell names also appear in Stanford_2, and the remaining ones are
reference cells. MICH (40 NMC111 pouch cells, 2.36 Ah, 1C charge, 25/45 °C) is used as the second cell type.

Both datasets pass the paper's eligibility criteria unchanged (`plan_datasets.py`); no criterion is modified.
Formation protocols are not given in the processed metadata, so no formation-shift test is possible.

## Extraction (unchanged rules)

One window every 10th cycle, CC segment at 1C within ±5 %, 128 points, SOH between 50 and 110 %,
reference capacity = median of the first ten cycles. Windows follow the existing rule (eligible window of
the dataset; intersection of the eligible windows when two datasets are combined):

| Test | Cells | Window |
|---|---|---|
| V1 | Stanford_2 | 3.887–4.382 V (eligible window of Stanford_2) |
| V3 | MICH and Stanford_2 | 3.887–4.185 V (intersection with MICH's 3.763–4.185 V) |

Cell names are prefixed (`STAN_T30_`, `MICH_T<T>_`) so that the unchanged pipeline reads the temperature
and the cell type (`make_validation_npz.py`); no value is changed.
Jobs: `scripts/slurm/run_validation_prep.slurm`, then `run_validation_seed.slurm` with SEED = 0, 1, 2.

## Protocols and models

- **V1, in-domain**: 5-fold split grouped by cell on Stanford_2 (`--mode cell`).
- **V3, new cell type**: train on one cell type at all its temperatures, test on the other
  (`--mode chem`: MICH → Stanford_2 at 30 °C; Stanford_2 → MICH at 25 °C and 45 °C).
- The 12 architectures and their variants as in the paper, 3 seeds, nominal fallback (ridge on ΔQ/Q_nom
  and T), cell-level envelope with q = 0.99, k = 10, 8 PCA components per block.

## Pre-registered criteria (`src/validation_report.py`)

| | Criterion | Pass if |
|---|---|---|
| P1 | V1: no in-domain cost | for every expert variant, upper bound of the 90 % bootstrap interval of MAE(envelope) − MAE(expert) per test cell < +0.05 SOH points |
| P2 | V3: the gate detects the new cell type | median s/q > 1 for at least 90 % of test cells (cell × seed) |
| P3 | V3: the envelope stays close to the better of expert and fallback | mean regret ≤ 0.5 and worst regret ≤ 2.5 SOH points over expert variants (paper: 0.10 and 2.35) |

Reported without criterion: expert, fallback and envelope MAE per split, share of cells where the fallback
beats the expert. Prior expectation, stated here: the fallback may not transfer between MICH and Stanford_2
(different formats and Q_nom, as with the blended Tongji cells); if so, P3 can fail even when P2 passes, and
this will be reported as the second failure mode of the paper, not hidden.
