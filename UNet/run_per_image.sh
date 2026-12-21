#!/bin/sh
# Trainings of the U-Net with AIA 193 standardized image by image (UNet.train --per-image), to
# compare with those of UNet/run_comparison.sh, standardized with fixed statistics. The options
# are those of the AIA-only U-Net runs there, but --per-image; the runs are named
# <targets>_stdimg_unet_s<seed>. A run already evaluated is skipped.
#
# Usage, from the repository root: sh UNet/run_per_image.sh <union|spoca_pruned|acwe112> [seed ...]
# (default seeds: 0 1 2). PYTHON and COMMON override the interpreter and the common options, e.g.
# on the wsl server: PYTHON=.venv/bin/python COMMON="--cache-dir runs/cache" with
# TF_GPU_ALLOCATOR=cuda_malloc_async and CUDA_VISIBLE_DEVICES set.
set -e
PYTHON=${PYTHON:-.venv-gpu/bin/python}
COMMON=${COMMON:---cache-dir runs/cache --gpu-memory 32}
RUNS=runs/per_image
targets=$1
shift
case $targets in
    acwe112) target="--target acwe" subset="--train-samples 112 --validation-samples 23" figures="--figures 24" ;;
    *) target="--target $targets --confidence 0.8" subset= figures= ;;
esac
mkdir -p $RUNS
for seed in ${*:-0 1 2}; do
    name=${targets}_stdimg_unet_s$seed
    if ls $RUNS/$name/test_*/scores.json > /dev/null 2>&1; then continue; fi
    echo "=== $name $(date)"
    $PYTHON -m UNet.train --run-dir $RUNS/$name $COMMON $target --standardize --per-image --no-res-block \
        --seed $seed --epochs 100 $subset > $RUNS/$name.log 2>&1
    $PYTHON -m UNet.predict $RUNS/$name/best.keras $COMMON $target $figures >> $RUNS/$name.log 2>&1
    tail -n 2 $RUNS/$name.log
done
echo "=== done $(date)"
