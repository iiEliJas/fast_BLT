#!/usr/bin/env bash
set -euo pipefail

: "${KAGGLE_USERNAME:?export KAGGLE_USERNAME=<your kaggle username>}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/kaggle/secret/hf_token.txt"
STAGE="$ROOT/build/kaggle-secret"
REF="$KAGGLE_USERNAME/fblt-secrets"

mkdir -p "$(dirname "$SRC")"
if [ ! -s "$SRC" ]; then
  echo "missing $SRC" >&2
  echo "put a write-scoped Hugging Face token there first:" >&2
  echo "  mkdir -p kaggle/secret && printf '%s' 'hf_...' > kaggle/secret/hf_token.txt" >&2
  exit 1
fi

rm -rf "$STAGE"
mkdir -p "$STAGE"
cp "$SRC" "$STAGE/hf_token.txt"
printf '{\n  "title": "fBLT runner secrets",\n  "id": "%s",\n  "licenses": [{"name": "CC0-1.0"}]\n}\n' \
  "$REF" > "$STAGE/dataset-metadata.json"

if kaggle datasets files "$REF" >/dev/null 2>&1; then
  kaggle datasets version -p "$STAGE" -m "hf token" -r skip
else
  kaggle datasets create -p "$STAGE" -r skip
fi

for _ in $(seq 1 60); do
  S=$(kaggle datasets status "$REF" 2>&1 | tail -1 | tr -d '[:space:]')
  if [ "$S" = "ready" ]; then
    echo "$REF ready; attach it to the kernel with kaggle/push.sh --dataset"
    exit 0
  fi
  sleep 10
done
echo "$REF did not become ready" >&2
exit 1
