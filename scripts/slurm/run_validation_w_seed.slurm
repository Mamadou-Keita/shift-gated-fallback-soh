#!/bin/bash
# Frozen-method validation W1/W2, step 2: all experts + envelope for one seed. Unchanged code and parameters,
# calibration --calib firstk --calib-k 5. Training on Tongji only (--train-chem TJ): CALCE and UL_PUR are test
# sets only. Protocol: docs/VALIDATION_PROTOCOL_W.md.
#   sbatch --export=ALL,SEED=0 --dependency=afterok:<prep job id> run_validation_w_seed.slurm   (then SEED=1, 2)
#SBATCH --job-name=valw_seed
#SBATCH --account=<your_account>@v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=logs/valw_seed_%j.out
#SBATCH --error=logs/valw_seed_%j.out
set -u
SEED=${SEED:?set SEED=0, 1 or 2}
cd $WORK/Inversion/v12
mkdir -p logs
python -c "import sklearn, torch; print('GPU :', torch.cuda.is_available())" || exit 1
export R=$WORK/Inversion/results
V=$R/validation_W
for EXP in W1 W2; do
  export NPZ=$V/$EXP.npz
  [ -f "$NPZ" ] || { echo "missing $NPZ (run run_validation_w_prep.slurm first)"; exit 1; }
  export OPTS_STR="--temp-regex _T(\d+)_ --chem-regex ^(TJ|CALCE|ULPUR)_ --train-chem TJ"; export MODES="chem"
  export OUTROOT=$V/${EXP}_s$SEED
  mkdir -p $OUTROOT
  NT=8 \
  MODEL_GROUPS="HGB,MLP CNN LSTM,CPMLP CPTransformer DLinear,PatchTST iTransformer PatchMLP,ConvTimeNet,GPR" \
  EXTRA="--ext-repo $WORK/Inversion/v12/BatteryMFormer --seed-offset $SEED" \
  bash run_lit.sh || { echo "run_lit.sh failed ($EXP)"; exit 1; }
  python gated_wrapper.py --npz $NPZ $OPTS_STR --protocols $MODES --calib firstk --calib-k 5 --dump-cycles \
    --lit-root $OUTROOT --out $OUTROOT/wrap > logs/valw_${EXP}_s${SEED}_wrap.log 2>&1 \
    || { echo "envelope failed ($EXP)"; tail -5 logs/valw_${EXP}_s${SEED}_wrap.log; exit 1; }
  grep "Alignement" logs/valw_${EXP}_s${SEED}_wrap.log
  echo "done: $OUTROOT/wrap"
done
