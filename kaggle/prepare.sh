#!/usr/bin/env bash
set -euo pipefail

: "${KAGGLE_USERNAME:?export KAGGLE_USERNAME=<your kaggle username>}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="$ROOT/build/kaggle-dataset"
cd "$ROOT"

rm -rf "$STAGE"
mkdir -p "$STAGE"

cp kaggle/dataset/dataset-metadata.json "$STAGE/"
cp data/simplewiki/train.bin data/simplewiki/heldout.bin "$STAGE/"
cp runs/simplewiki/entropy_lm.fblt "$STAGE/"
# Tracked tree only: commit before running this so csrc/ matches the kernel.
git archive --format=tar.gz -o "$STAGE/source.tar.gz" HEAD

sed -i "s/__KAGGLE_USER__/${KAGGLE_USERNAME}/" "$STAGE/dataset-metadata.json"

du -sh "$STAGE"
ls -lh "$STAGE"
