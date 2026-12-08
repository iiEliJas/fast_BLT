#!/usr/bin/env bash
set -euo pipefail

: "${KAGGLE_USERNAME:?export KAGGLE_USERNAME=<your kaggle username>}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
DATASET="$ROOT/build/kaggle-dataset"
KERNEL="$ROOT/build/kaggle-kernel"
REF="$KAGGLE_USERNAME/fblt-simplewiki"
KERNEL_REF="$KAGGLE_USERNAME/fblt-30m-train"

UPLOAD_DATASET=0
NO_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dataset) UPLOAD_DATASET=1 ;;
    --no-run) NO_RUN=1 ;;
    *) echo "unknown option $arg (expected --dataset and/or --no-run)" >&2; exit 2 ;;
  esac
done

if kaggle datasets files "$REF" >/dev/null 2>&1; then
  DATASET_EXISTS=1
else
  DATASET_EXISTS=0
fi

# The staged dataset is only needed to create or version it. A session push from
# another machine just needs the kernel files, which are a few kilobytes.
if [ "$UPLOAD_DATASET" = 1 ] || [ "$DATASET_EXISTS" = 0 ]; then
  if [ ! -d "$DATASET" ]; then
    echo "missing $DATASET; run kaggle/prepare.sh first" >&2
    exit 1
  fi
fi

if [ "$DATASET_EXISTS" = 1 ]; then
  if [ "$UPLOAD_DATASET" = 1 ]; then
    kaggle datasets version -p "$DATASET" -m "corpus + entropy LM + source snapshot" -r skip
  fi
else
  kaggle datasets create -p "$DATASET" -r skip
fi

rm -rf "$KERNEL"
mkdir -p "$KERNEL"
cp kaggle/kernel/train.py kaggle/kernel/kernel-metadata.json "$KERNEL/"
sed -i "s/__KAGGLE_USER__/${KAGGLE_USERNAME}/" "$KERNEL/kernel-metadata.json"

if [ "$NO_RUN" = 1 ]; then
  kaggle kernels push -p "$KERNEL" --accelerator NvidiaTeslaT4 --no-run
else
  # 12 h is the batch ceiling. KAGGLE_TIMEOUT lets a short calibration run
  # request less, which the scheduler can fit into a smaller slot.
  kaggle kernels push -p "$KERNEL" --accelerator NvidiaTeslaT4 -t "${KAGGLE_TIMEOUT:-43200}"
  kaggle kernels status "$KERNEL_REF"
fi
