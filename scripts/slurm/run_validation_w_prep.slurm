#!/bin/bash
# Frozen-method validation W1/W2, step 1 (no model): extract the charging windows, build W1.npz and W2.npz.
# Protocol: docs/VALIDATION_PROTOCOL_W.md (committed before this job is run).
#   sbatch --export=ALL run_validation_w_prep.slurm
#SBATCH --job-name=valw_prep
#SBATCH --account=<your_account>@v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH --output=logs/valw_prep_%j.out
#SBATCH --error=logs/valw_prep_%j.out
set -eu
cd $WORK/Inversion/v12
mkdir -p logs
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
P=$WORK/SODA_Battery/datasets/processed
V=$WORK/Inversion/results/validation_W
mkdir -p $V/extract
# same extraction rules as the paper: 1 window every 10th cycle, CC step at each dataset's eligible C-rate
# (plan_datasets.py) within the default +-5 %, 128 points; window = intersection of the eligible windows
X="--cycle-stride 10 --no-hgb --n-jobs 8"
# W1: Tongji 3.326-4.185 V  and  CALCE 3.847-4.182 V  ->  3.847-4.182 V
python identifiability_test.py run --data-dir $P/Tongji --v-low 3.847 --v-high 4.182 --cc-crate 0.50 $X --out $V/extract/tj_w1
python identifiability_test.py run --data-dir $P/CALCE  --v-low 3.847 --v-high 4.182 --cc-crate 0.50 $X --out $V/extract/calce
# W2: Tongji 3.326-4.185 V  and  UL_PUR 3.423-4.185 V  ->  3.423-4.185 V
python identifiability_test.py run --data-dir $P/Tongji --v-low 3.423 --v-high 4.185 --cc-crate 0.50 $X --out $V/extract/tj_w2
python identifiability_test.py run --data-dir $P/UL_PUR --v-low 3.423 --v-high 4.185 --cc-crate 0.47 $X --out $V/extract/ulpur
# Tongji NCA + NCM only (Tongji1, Tongji2), as in the paper's main experiments
python make_validation_npz.py --out $V/W1.npz --keep TJ=^Tongji[12] TJ=$V/extract/tj_w1/samples.npz CALCE=$V/extract/calce/samples.npz
python make_validation_npz.py --out $V/W2.npz --keep TJ=^Tongji[12] TJ=$V/extract/tj_w2/samples.npz ULPUR=$V/extract/ulpur/samples.npz
echo "done: $V/W1.npz $V/W2.npz"
