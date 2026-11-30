#!/bin/bash
# One-at-a-time sensitivity of the final method (firstk K = 5, self-referenced causal fallback with 3
# reference windows, q = 0.99, k = 10, 8 PCA components): each configuration changes one parameter.
# No training: cached expert predictions of the paper runs and of the validation W1/W2.
#   sbatch --export=ALL run_sensitivity.slurm      (from $WORK/Inversion/v12, mamba3 environment active)
#SBATCH --job-name=sensit
#SBATCH --account=<your_account>@v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=20:00:00
#SBATCH --output=logs/sensit_%j.out
#SBATCH --error=logs/sensit_%j.out
set -u
cd $WORK/Inversion/v12
mkdir -p logs
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
R=$WORK/Inversion/results
S=$R/sensitivity
VW=$R/validation_W
mkdir -p $S
T="--npz $R/benchT_Tongji/samples.npz --include-regex ^Tongji[12] --temp-regex CY(\d+)- --chem-regex ^(Tongji\d)"
B="--npz $R/benchT_Tongji/samples.npz --include-regex ^Tongji --temp-regex CY(\d+)- --chem-regex ^(Tongji3|Tongji) --protocols chem"
M="--npz $R/benchT_MICH/samples.npz --include-regex ^MICH --temp-regex _(\d+)C_0 --chem-regex MICH_(BL|MC)Form"
I5="--npz $R/ISU/samples.npz --include-regex ^ISU_c5_ --temp-regex _T(\d+)_ --chem-regex _ch(A|B|C)_ --protocols cell chem"
IR="--npz $R/ISU/samples.npz --temp-regex _T(\d+)_ --chem-regex ^ISU_(c\d)_ --protocols chemcv"
IM="--npz $R/ISU/samples.npz --temp-regex ^ISU_c(\d)_ --chem-regex ^ISU_(c\d)_ --protocols cell"
W="--temp-regex _T(\d+)_ --chem-regex ^(TJ|CALCE|ULPUR)_ --train-chem TJ --protocols chem"
root () { if [ "$2" = 0 ]; then echo "$1"; else echo "$R/seeds/${3}_s$2"; fi; }
BASE="--calib firstk --calib-k 5 --fallback selfref --ref-mode causal --ref-k 3 --gate-q 0.99 --gate-k 10 --n-pca 8"
# configuration name | override (the last value of an option wins)
CONFIGS="default|
q0.95|--gate-q 0.95
q0.975|--gate-q 0.975
q0.995|--gate-q 0.995
k3|--gate-k 3
k30|--gate-k 30
k100|--gate-k 100
pca4|--n-pca 4
pca12|--n-pca 12
pca16|--n-pca 16
K3|--calib-k 3
K10|--calib-k 10
ref1|--ref-k 1
ref5|--ref-k 5"
FAIL=0
run () {  # cfg override name options lit_root seed
  out=$S/$1/${3}_s$6
  [ -f $out/cells.csv ] && return
  python gated_wrapper.py $4 $BASE $2 --lit-root $5 --out $out < /dev/null > $out.log 2>&1 \
    || { echo "!!! $1 $3 s$6 stopped:"; tail -3 $out.log; FAIL=1; }
}
while IFS='|' read -r cfg ov; do
  echo "=== $(date +%H:%M) $cfg ($ov)"
  mkdir -p $S/$cfg
  for s in 0 1 2; do
    run $cfg "$ov" Tongji       "$T"  $(root $R $s Tongji)                   $s
    run $cfg "$ov" Tongji_blend "$B"  $(root $R/Tongji_blend $s Tongji_blend) $s
    run $cfg "$ov" MICH         "$M"  $(root $R/MICH $s MICH)                 $s
    run $cfg "$ov" ISU_c5       "$I5" $(root $R/ISU_c5 $s ISU_c5)             $s
    run $cfg "$ov" ISU_rate     "$IR" $(root $R/ISU_rate $s ISU_rate)         $s
    run $cfg "$ov" ISU_ratemix  "$IM" $(root $R/ISU_ratemix $s ISU_ratemix)   $s
    run $cfg "$ov" W1 "--npz $VW/W1.npz $W" $VW/W1_s$s $s
    run $cfg "$ov" W2 "--npz $VW/W2.npz $W" $VW/W2_s$s $s
  done
done <<< "$CONFIGS"
[ $FAIL = 0 ] || echo ">>> AT LEAST ONE RUN STOPPED, see above"
python sensitivity_summary.py --root $S --out $S/summary
