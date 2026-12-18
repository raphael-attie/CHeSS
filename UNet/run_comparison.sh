#!/bin/sh
# Runs of the comparison of the two architectures (U-Net, Res-UNet) on three sets of targets:
# the union and the pruned SPoCA targets of the STRIDE CH_Datasets (confidence 0.8), from the
# AIA 193 image alone ("std") and with the HMI magnetogram as a second input channel
# ("std_hmi"), and the ACWE masks, once with all their training images and once with as many
# as the STRIDE sets. All with standardized inputs. The first runs, on AIA 193 images scaled
# from 0 to 1, come last: they show what the standardization changes.
# Each run is trained, then evaluated on its test set. A run already evaluated is skipped, so
# the script can be restarted. UNet.compare then draws the figures.
#
# Usage, from the repository root: sh UNet/run_comparison.sh [seed ...]    (default: 0 1 2)
set -e
PYTHON=${PYTHON:-.venv-gpu/bin/python}
RUNS=runs/comparison
COMMON="--cache-dir runs/cache --gpu-memory 32"

run() {  # run <name> <options of the set of targets> <options of UNet.predict> <options of UNet.train>
    # sh has no local variables: these names must differ from those of the loops below.
    run_name=$1 run_target=$2 run_predict=$3 run_train=$4
    if ls $RUNS/$run_name/test_*/scores.json > /dev/null 2>&1; then return; fi
    echo "=== $run_name"
    $PYTHON -m UNet.train --run-dir $RUNS/$run_name $COMMON $run_target $run_train > $RUNS/$run_name.log 2>&1
    $PYTHON -m UNet.predict $RUNS/$run_name/best.keras $COMMON $run_target $run_predict >> $RUNS/$run_name.log 2>&1
    tail -n 2 $RUNS/$run_name.log
}

mkdir -p $RUNS
subset="--train-samples 112 --validation-samples 23"
for seed in ${*:-0 1 2}; do
    # Nothing but the magnetogram differs between a run and the one of the same name with "_hmi".
    for target in union spoca_pruned; do
        for inputs in std std_hmi; do
            if [ $inputs = std ]; then hmi=; else hmi=--hmi; fi
            train="--standardize $hmi --seed $seed --epochs 100"
            run ${target}_${inputs}_unet_s$seed "--target $target --confidence 0.8" "" "--no-res-block $train"
            run ${target}_${inputs}_resunet_s$seed "--target $target --confidence 0.8" "" "--res-block $train"
        done
    done
    # As many ACWE training and validation images as in a STRIDE set, for as many epochs.
    train="--standardize --seed $seed --epochs 100 $subset"
    run acwe112_std_unet_s$seed "--target acwe" "--figures 24" "--no-res-block $train"
    run acwe112_std_resunet_s$seed "--target acwe" "--figures 24" "--res-block $train"
    # All the ACWE images: 14 times more per epoch than a STRIDE set, so fewer epochs. Trained once.
    if [ $seed = 0 ]; then
        run acwe_std_unet_s0 "--target acwe" "--figures 24" "--standardize --no-res-block --seed 0 --epochs 15"
        run acwe_std_resunet_s0 "--target acwe" "--figures 24" "--standardize --res-block --seed 0 --epochs 15"
    fi
done

# The first runs, on AIA 193 images scaled from 0 to 1 and not standardized: the STRIDE sets
# with two seeds, the ACWE masks with one.
for seed in 0 1; do
    for target in union spoca_pruned; do
        run ${target}_unet_s$seed "--target $target --confidence 0.8" "" "--no-res-block --seed $seed --epochs 100"
        run ${target}_resunet_s$seed "--target $target --confidence 0.8" "" "--res-block --seed $seed --epochs 100"
    done
done
run acwe_unet_s0 "--target acwe" "--figures 24" "--no-res-block --seed 0 --epochs 15"
run acwe_resunet_s0 "--target acwe" "--figures 24" "--res-block --seed 0 --epochs 15"
run acwe112_unet_s0 "--target acwe" "--figures 24" "--no-res-block --seed 0 --epochs 100 $subset"
run acwe112_resunet_s0 "--target acwe" "--figures 24" "--res-block --seed 0 --epochs 100 $subset"
