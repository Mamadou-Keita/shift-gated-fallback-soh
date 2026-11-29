#!/bin/bash
# Frozen-method validation, step 1 (CPU, no model): extract the charging windows and build V1.npz, V3.npz.
# Protocol: docs/VALIDATION_PROTOCOL.md (committed before this job is run).
#   sbatch --export=ALL run_validation_prep.slurm
#SBATCH --job-name=val_prep
#SBATCH --account=<your_account>@v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH --output=logs/val_prep_%j.out
#SBATCH --error=logs/val_prep_%j.out
set -eu
cd $WORK/Inversion/v12
mkdir -p logs
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
P=$WORK/SODA_Battery/datasets/processed
V=$WORK/Inversion/results/validation
mkdir -p $V/extract
# same extraction rules as the paper (1 window every 10th cycle, CC +-5 %, 128 points); windows = the
# eligible window of Stanford_2 from plan_datasets.py (V1) and its intersection with MICH's (V3)
X="--cc-crate 1.00 --cycle-stride 10 --no-hgb --n-jobs 8"
python identifiability_test.py run --data-dir $P/Stanford_2 --v-low 3.887 --v-high 4.382 $X --out $V/extract/stan_own
python identifiability_test.py run --data-dir $P/Stanford_2 --v-low 3.887 --v-high 4.185 $X --out $V/extract/stan_common
python identifiability_test.py run --data-dir $P/MICH       --v-low 3.887 --v-high 4.185 $X --out $V/extract/mich_common
python make_validation_npz.py --out $V/V1.npz STAN=$V/extract/stan_own/samples.npz
python make_validation_npz.py --out $V/V3.npz MICH=$V/extract/mich_common/samples.npz STAN=$V/extract/stan_common/samples.npz
echo "done: $V/V1.npz $V/V3.npz"
