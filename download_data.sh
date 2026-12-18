#!/usr/bin/env bash
# Download the preprocessed epochs of OpenNeuro ds003626 (Inner Speech, Nieto et al. 2022, CC0).
# About 6 GB. Usage: bash download_data.sh [target_dir]
set -e
ROOT=${1:-data/ds003626}
for s in 01 02 03 04 05 06 07 08 09 10; do for ses in 01 02 03; do
  for f in eeg-epo.fif events.dat; do
    k=derivatives/sub-$s/ses-$ses/sub-${s}_ses-${ses}_$f
    mkdir -p "$ROOT/$(dirname $k)"
    [ -s "$ROOT/$k" ] || curl -sf --retry 4 -o "$ROOT/$k" "https://s3.amazonaws.com/openneuro.org/ds003626/$k"
  done
done; echo "sub-$s done"; done
