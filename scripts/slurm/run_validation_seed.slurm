#!/bin/bash
# Frozen-method validation, step 2: all experts + envelope for one seed, V1 (Stanford_2 in-domain) and
# V3 (MICH <-> Stanford_2). Unchanged code and parameters. Protocol: docs/VALIDATION_PROTOCOL.md.
#   sbatch --export=ALL,SEED=0 --dependency=afterok:<prep job id> run_validation_seed.slurm   (then SEED=1, 2)
#SBATCH --job-name=val_seed
#SBATCH --account=<your_account>@v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=logs/val_seed_%j.out
#SBATCH --error=logs/val_seed_%j.out
set -u
SEED=${SEED:?set SEED=0, 1 or 2}
cd $WORK/Inversion/v12
mkdir -p logs
python -c "import sklearn, torch; print('GPU :', torch.cuda.is_available())" || exit 1
export R=$WORK/Inversion/results
V=$R/validation
for EXP in V1 V3; do
  export NPZ=$V/$EXP.npz
  [ -f "$NPZ" ] || { echo "missing $NPZ (run run_validation_prep.slurm first)"; exit 1; }
  if [ $EXP = V1 ]; then
    export OPTS_STR="--include-regex ^STAN_ --temp-regex _T(\d+)_ --chem-regex ^(MICH|STAN)_"; export MODES="cell"
  else
    export OPTS_STR="--temp-regex _T(\d+)_ --chem-regex ^(MICH|STAN)_"; export MODES="chem"
  fi
  export OUTROOT=$V/${EXP}_s$SEED
  mkdir -p $OUTROOT
  NT=8 \
  MODEL_GROUPS="HGB,MLP CNN LSTM,CPMLP CPTransformer DLinear,PatchTST iTransformer PatchMLP,ConvTimeNet,GPR" \
  EXTRA="--ext-repo $WORK/Inversion/v12/BatteryMFormer --seed-offset $SEED" \
  bash run_lit.sh || { echo "run_lit.sh failed ($EXP)"; exit 1; }
  python gated_wrapper.py --npz $NPZ $OPTS_STR --protocols $MODES --dump-cycles --lit-root $OUTROOT \
    --out $OUTROOT/wrap > logs/val_${EXP}_s${SEED}_wrap.log 2>&1 || { echo "envelope failed ($EXP)"; tail -5 logs/val_${EXP}_s${SEED}_wrap.log; exit 1; }
  grep "Alignement" logs/val_${EXP}_s${SEED}_wrap.log
  echo "done: $OUTROOT/wrap"
done
