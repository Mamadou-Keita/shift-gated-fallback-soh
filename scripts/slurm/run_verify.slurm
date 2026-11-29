#!/bin/bash
# Verification job (review): no training, cached expert predictions only.
#   A. Re-run the envelope for every dataset and seed into $R/verify, with the alignment check
#      (nominal fallback recomputed = cached fallback, else the run stops), and compare every MAE with the
#      original runs in $R/review6/wrap (and $R/ISU_ratemix/wrap for the both-currents control).
#   B. In-domain (and benign-shift) equivalence test, TOST with margin ±0.05 SOH points, unit = test cell,
#      on all windows and on the first 3 windows of each cell.
#   C. Additive temperature term vs interactions, chosen by inner leave-one-temperature-out on training
#      cells only (Tongji).
#   sbatch --export=ALL run_verify.slurm      (from $WORK/Inversion/v12, with the mamba3 environment active)
#SBATCH --job-name=verify
#SBATCH --account=<your_account>@v100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=12:00:00
#SBATCH --output=logs/verify_%j.out
#SBATCH --error=logs/verify_%j.out
set -u
cd $WORK/Inversion/v12
mkdir -p logs
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
R=$WORK/Inversion/results
V=$R/verify
mkdir -p $V
T="--npz $R/benchT_Tongji/samples.npz --include-regex ^Tongji[12] --temp-regex CY(\d+)- --chem-regex ^(Tongji\d)"
B="--npz $R/benchT_Tongji/samples.npz --include-regex ^Tongji --temp-regex CY(\d+)- --chem-regex ^(Tongji3|Tongji) --protocols chem"
M="--npz $R/benchT_MICH/samples.npz --include-regex ^MICH --temp-regex _(\d+)C_0 --chem-regex MICH_(BL|MC)Form"
I5="--npz $R/ISU/samples.npz --include-regex ^ISU_c5_ --temp-regex _T(\d+)_ --chem-regex _ch(A|B|C)_ --protocols cell chem"
IR="--npz $R/ISU/samples.npz --temp-regex _T(\d+)_ --chem-regex ^ISU_(c\d)_ --protocols chemcv"
IM="--npz $R/ISU/samples.npz --temp-regex ^ISU_c(\d)_ --chem-regex ^ISU_(c\d)_ --protocols cell"
root () { if [ "$2" = 0 ]; then echo "$1"; else echo "$R/seeds/${3}_s$2"; fi; }

echo "######## A. envelope re-run with alignment check"
FAIL=0
run () {  # name options lit_root reference_dir seed
  if python gated_wrapper.py $2 --dump-cycles --lit-root $3 --out $V/${1}_s$5 > $V/${1}_s$5.log 2>&1; then
    grep "Alignement" $V/${1}_s$5.log
    python compare_results.py $4 $V/${1}_s$5 --tol 0.005 || FAIL=1
  else
    echo "!!! $1 seed $5 stopped:"; tail -3 $V/${1}_s$5.log; FAIL=1
  fi
}
for s in 0 1 2; do
  echo "=== seed $s"
  run Tongji       "$T"  $(root $R $s Tongji)                   $R/review6/wrap/Tongji_s$s       $s
  run Tongji_blend "$B"  $(root $R/Tongji_blend $s Tongji_blend) $R/review6/wrap/Tongji_blend_s$s $s
  run MICH         "$M"  $(root $R/MICH $s MICH)                 $R/review6/wrap/MICH_s$s         $s
  run ISU_c5       "$I5" $(root $R/ISU_c5 $s ISU_c5)             $R/review6/wrap/ISU_c5_s$s       $s
  run ISU_rate     "$IR" $(root $R/ISU_rate $s ISU_rate)         $R/review6/wrap/ISU_rate_s$s     $s
  run ISU_ratemix  "$IM" $(root $R/ISU_ratemix $s ISU_ratemix)   $(root $R/ISU_ratemix $s ISU_ratemix)/wrap $s
done
[ $FAIL = 0 ] && echo ">>> A: all runs aligned and identical to the originals (tol 0.005)" \
              || echo ">>> A: AT LEAST ONE RUN DIFFERS OR STOPPED, see above"

echo; echo "######## B. equivalence tests"
f () { echo "$V/${1}_s0/$2,$V/${1}_s1/$2,$V/${1}_s2/$2"; }
python equivalence_test.py Tongji=$(f Tongji cells.csv) MICH=$(f MICH cells.csv) ISU=$(f ISU_c5 cells.csv) \
  ISUmix=$(f ISU_ratemix cells.csv) --protocol cell --margin 0.05 \
  --cycles Tongji=$(f Tongji cycles.csv) MICH=$(f MICH cycles.csv) ISU=$(f ISU_c5 cycles.csv) \
  ISUmix=$(f ISU_ratemix cycles.csv) --first-windows 3 --out $V/equivalence_cell
python equivalence_test.py MICH=$(f MICH cells.csv) ISU=$(f ISU_c5 cells.csv) --protocol chem --margin 0.05 \
  --out $V/equivalence_benign

echo; echo "######## C. additive vs interactions, inner leave-one-temperature-out (Tongji)"
python internal_model_choice.py $T --protocols cell chem temp chemtemp --out $V/internal_choice
echo done
