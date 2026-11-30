# Frozen-method validation W1/W2 (pre-registered)

Written and committed **before** any W1/W2 data were extracted or any model was run. Every result is
reported, whatever its outcome.

## Why a second validation

The first frozen validation (`VALIDATION_PROTOCOL.md`) passed P1 and failed P2 and P3 on V3
(MICH ↔ Stanford_2). The post hoc analysis (`explore_v3.py`, `explore_v3_threshold.py`) traced the gate
failure to the threshold q: pooled over windows, the held-out training scores are dominated by a few
outlying training cells. The calibration that takes one value per held-out cell, the median score of its
first K = 5 windows (`--calib firstk --calib-k 5`, already in the code as a sensitivity variant), is adopted
as the method. Because this choice was made after seeing V3, V3 is no longer an independent test of it.
This validation tests it on data that never entered the design of the method.

## Method (frozen)

The paper's envelope at the commit that adds this file, unchanged, with `--calib firstk --calib-k 5`:
same experts (12 architectures and their variants), nominal fallback (ridge on ΔQ/Q_nom and T), score,
q = 0.99, k = 10, 8 PCA components per block, cell-level causal median. On the paper's 228 cases this
calibration gives mean regret 0.35 (published calibration 0.36), worst 8.07 for both, and the in-domain
equivalence still holds; this was checked before this protocol and is reported as such.

## Data

| Role | Dataset | Cells | Chemistry, format | Q_nom | T | CC step |
|---|---|---|---|---|---|---|
| Training | Tongji1 + Tongji2 (as in the paper) | NCA and NCM 18650 | 3.5 Ah | 25/35/45 °C | 0.50C |
| Test W1 | CALCE | 13 | LiCoO2 / graphite, prismatic | 1.1 Ah | 25 °C | 0.50C |
| Test W2 | UL_PUR | 10 | LiCoO2 + LiNi0.4Co0.4Mn0.2O2, 18650 | 3.4 Ah | 23 °C | 0.47C |

Prior use, checked on the result folders and job scripts before this protocol: no result folder or job of the
method (score, gate, fallback, envelope, experts) contains CALCE or UL_PUR. CALCE was used once, in an October
2026 pilot of a different pipeline (abstention between NASA and CALCE, 4 + 4 cells), before the design of this
method started (2026-10-31). Both datasets also appear in an unrelated project of the authors. HUST is not
used: it entered out-of-distribution experiments that preceded the gate.

**Eligibility.** CALCE and UL_PUR pass criteria C2–C5 of `plan_datasets.py` unchanged and fail only C1
(at least 15 cells). C1 exists to have enough cells to train and test within a dataset. The rule fixed here:
a dataset used **only as a test set** (never for training, never for calibration) does not need C1; C2–C5
still apply. No other criterion is changed.

## Extraction (unchanged rules)

One window every 10th cycle, CC segment at the dataset's eligible C-rate within ±5 %, 128 points, SOH between
50 and 110 %, reference capacity = median of the first ten cycles. Window = intersection of the eligible
windows (`plan_datasets.py`):

| Test | Eligible windows | Common window |
|---|---|---|
| W1 | Tongji 3.326–4.185 V, CALCE 3.847–4.182 V | 3.847–4.182 V |
| W2 | Tongji 3.326–4.185 V, UL_PUR 3.423–4.185 V | 3.423–4.185 V |

Cell names are prefixed (`TJ_T<T>_`, `CALCE_T25_`, `ULPUR_T23_`) by `make_validation_npz.py`; no value is changed.
Jobs: `scripts/slurm/run_validation_w_prep.slurm`, then `run_validation_w_seed.slurm` with SEED = 0, 1, 2.

## Protocol

Train on all Tongji1 + Tongji2 cells (all temperatures), test on every cell of the other dataset
(`--mode chem --train-chem TJ`: only the splits trained on Tongji are run; CALCE and UL_PUR are never used
for training or calibration). 3 seeds.

## Pre-registered criteria (`src/validation_report_w.py`)

For each of W1 and W2:

| | Criterion | Pass if |
|---|---|---|
| G | the gate detects the new cells | median s/q > 1 for at least 90 % of test cells (cell × seed) |
| R | the envelope stays close to the better of expert and fallback | mean regret ≤ 0.5 and worst regret ≤ 2.5 SOH points over expert variants |

The validation passes if G and R pass on both W1 and W2. Reported without criterion: expert, fallback and
envelope MAE, share of cells where the fallback beats the expert. No in-domain criterion: 10–13 cells are too
few for a grouped in-domain test; in-domain cost was tested on Stanford_2 (P1, passed) and on the paper's data.

## Risks stated before the runs

- The fallback may not transfer: Q_nom differs (1.1 and 3.4 Ah vs 3.5 Ah) and the amplitude–SOH relation can
  differ between products, as with the blended Tongji cells and V3. If so, R can fail even when G passes; it
  will be reported as the fallback failure mode, not hidden.
- CALCE cells were charged with two fast-charging protocols; only their 0.5C CC segment is used.
- UL_PUR is tested at 23 °C, slightly below the training range (25–45 °C); the fallback extrapolates in T.
- UL_PUR's CC step is 0.47C, Tongji's 0.50C.
