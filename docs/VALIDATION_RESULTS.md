# Validation results and design decisions

Chronological record. Pre-registered results are reported as specified in their protocol; analyses run
after seeing a result are marked **exploratory**. All values are SOH points (MAE per cell, mean over splits,
mean over 3 seeds); regret = MAE − MAE of the better of {expert, fallback}.

## 1. Validation V (pre-registered, `VALIDATION_PROTOCOL.md`)

Method as published (calibration `cycle`, nominal fallback). Stanford_2 in-domain (V1), MICH ↔ Stanford_2 (V3).

| Criterion | Result | Verdict |
|---|---|---|
| P1 in-domain non-inferiority | 12/12 variants, worst upper bound +0.0045 | PASS |
| P2 gate closes on ≥ 90 % of new-type cells | 3.6 % | FAIL |
| P3 regret mean ≤ 0.5, worst ≤ 2.5 | mean 6.24, worst 14.70 | FAIL |

**Exploratory diagnosis.** The shapes of the two cell types are separable (cell-level AUROC 1.000 with a
logistic classifier, 0.999 with the gate score trained on Stanford_2). The gate stayed open because the
threshold q, the 0.99 quantile of held-out training scores pooled over windows, was inflated by a few
outlying training cells (Stanford_2 → MICH: q = 220 for a median held-out score of 4.0; 3 cells own 70 % of
the top 1 % of held-out windows). Calibration variants of Section S2 on V3 (mean regret): cycle 6.24,
cell 6.18, cellmed 5.90, firstk 3.75.

**Decision.** Calibration `firstk` (one value per held-out training cell, median score of its first 5 windows)
adopted. On the paper's 228 cases: mean regret 0.35 (published 0.36), worst 8.07 (unchanged), in-domain
equivalence unchanged. V3 then informs the design and is no longer an independent test of it.

## 2. Validation W (pre-registered, `VALIDATION_PROTOCOL_W.md`)

Method: `firstk`, nominal fallback. Training Tongji1 + Tongji2; test-only CALCE (W1) and UL_PUR (W2).

| | Gate G (≥ 90 % of cells closed) | Fallback | Best expert | Envelope | Regret R (mean / worst) |
|---|---|---|---|---|---|
| W1 Tongji → CALCE | 100 %, median s/q 49 — PASS | 88.24 | 11.33 | 88.24 | 42.46 / 76.91 — FAIL |
| W2 Tongji → UL_PUR | 100 %, median s/q 15 — PASS | 7.69 | 2.32 | 7.67–7.70 | 2.34 / 5.36 — FAIL |

The gate detected both new products on every cell; the nominal fallback (absolute ΔQ/Q_nom learned on
Tongji) did not transfer to them.

**Deviations from the protocol text.** CALCE contains two cell formats in the processed release
(Q_nom 1.1 and 1.35 Ah), not only 1.1 Ah as stated; ΔQ is normalised by each cell's own Q_nom, so the
method is unaffected. UL_PUR yields 97 windows (about 10 per cell).

**Exploratory.** With the self-referenced fallback described in the Supplementary Material (amplitude divided by the median of the
cell's first windows, causal, 3 windows; already in the code and the paper as a variant), same runs, no
retraining:

| | Fallback | Envelope | Regret (mean / worst) |
|---|---|---|---|
| W1 | 9.45 | 9.45 | 0.00 / 0.00 |
| W2 | 2.81 | 2.73–2.82 | −0.01 / 0.43 |

On the paper's cases, envelope MAE with `firstk` + self-referenced fallback vs `firstk` + nominal fallback:

| Dataset, protocol | Nominal | Self-referenced |
|---|---|---|
| Tongji_blend, chem | 12.71 | 1.69 |
| MICH, chem + temp / temp | 4.99 / 4.69 | 3.50 / 3.50 |
| Tongji, chem + temp | 1.48 | 0.85 |
| ISU_rate, chemcv | 4.39 | 4.49 |
| all other dataset × protocol | — | within ±0.04 |

In-domain TOST (margin ±0.05): equivalence on all 4 datasets (pooled over experts); 57 of 84
dataset × expert tests equivalent, the others because the envelope is better than the expert (lower bound
below −0.05). Start-up false alarms on ISU (first 3 windows, up to 15 points on one cell) are unchanged.

**Decision.** Final method: calibration `firstk` (K = 5) and self-referenced causal fallback (3 reference
windows). Both were among the variants already described; the choice was informed by V3 and W, which are
therefore design data, not independent tests. Assumption added by the self-referenced fallback: each cell is
monitored from the start of its life (its first windows serve as reference). No clean eligible dataset
remains for a further independent validation; this is stated as a limitation.

## 3. Sensitivity (`run_sensitivity.slurm`, `sensitivity_summary.py`)

One parameter changed at a time around the final method (q, k, PCA components, K, reference windows), on
the paper's cases and on W1/W2. Results: `$R/sensitivity/summary/sensitivity.csv` (to be added here).
