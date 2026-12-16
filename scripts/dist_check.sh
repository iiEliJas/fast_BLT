#!/usr/bin/env bash
# Distributed transport and data-parallel equivalence check.
#
# Part 1 (transport): the NCCL build configures and links test_main against
# libnccl.so.2, the dynamic loader resolves libnccl through the RPATH, and
# world_size == 1 init/barrier/all-reduce/shutdown runs cleanly, which the test
# suite exercises through blt_dist_selftest (no GPU required).
#
# Part 2 (equivalence): one optimizer step over the same two samples must
# produce the same gradients whether the samples are accumulated in a single
# process (world 1, grad-accum 2) or split across two ranks (world 2,
# grad-accum 1, NCCL all-reduce). The dumps are byte-compared; if they are not
# byte-identical the script falls back to an f32 comparison and accepts only a
# float-reduction-noise difference (< 1e-6 relative Frobenius). The single-rank
# path is also run twice to show the loss log is reproducible and that it never
# creates the rendezvous file.
#
# Both ranks run on the one GPU in this box. Recent NCCL refuses two ranks on
# one device unless NCCL_MULTI_RANK_GPU_ENABLE=1; P2P is disabled because the
# cards are the same device.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

NCCLDIR="${NCCLDIR:-$ROOT/pysrc/.venv/lib/python3.11/site-packages/nvidia/nccl}"
BUILD="${BUILD:-build-nccl}"
ARCH="${ARCH:-89}"
TMP="${DIST_TMP:-/tmp/opencode}"
CORPUS="${CORPUS:-data/simplewiki/train.bin}"

if [[ ! -f "$NCCLDIR/include/nccl.h" || ! -e "$NCCLDIR/lib/libnccl.so.2" ]]; then
    echo "dist_check: no NCCL under $NCCLDIR (override with NCCLDIR=...)" >&2
    exit 1
fi

echo "== configure $BUILD =="
cmake -S . -B "$BUILD" \
    -DUSE_CUDA=ON -DUSE_NCCL=ON \
    -DNCCL_INCLUDE_DIR="$NCCLDIR/include" \
    -DNCCL_LIBRARY="$NCCLDIR/lib/libnccl.so.2" \
    -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
    -DCMAKE_BUILD_TYPE=Release >/dev/null

echo "== build test_main and train_blt_d =="
cmake --build "$BUILD" --target test_main train_blt_d -j >/dev/null

echo "== ldd: NCCL resolution =="
ldd "$BUILD/test_main" | grep -E 'nccl|cudart' || true
if ! ldd "$BUILD/test_main" | grep -q 'libnccl'; then
    echo "dist_check: test_main does not link libnccl" >&2
    exit 1
fi

echo "== full suite (includes blt_dist_selftest, world_size == 1) =="
"$BUILD/test_main"

# ---------------------------------------------------------------------------
# End-to-end: sharded path vs single-process path.
# ---------------------------------------------------------------------------
BIN="$BUILD/train_blt_d"
mkdir -p "$TMP"
INIT="$TMP/nccl.id"
SINGLE="$TMP/g_single.bin"
DDP="$TMP/g_ddp.bin"

COMMON=(
    --corpus "$CORPUS" --backend cuda
    --embed 64 --hidden 128 --enc-layers 1 --glob-layers 2 --dec-layers 1
    --window 128 --seed 11 --diffusion 1 --steps 1
    --scratch-mb 128 --cuda-scratch-mb 64 --model-mb 64
    --deterministic
)

FAIL=0
note_fail() {
    echo "  [FAIL] $*"
    FAIL=1
}

# Bit-identical, or float-reduction-noise. Sets CMP_VERDICT and prints the
# measured delta; returns 0 when the difference is acceptable.
f32_compare() {
    python3 - "$SINGLE" "$DDP" <<'PY'
import math
import struct
import sys

a = open(sys.argv[1], "rb").read()
b = open(sys.argv[2], "rb").read()
if len(a) != len(b):
    print(f"  size mismatch: single={len(a)} ddp={len(b)}")
    sys.exit(1)
n = len(a) // 4
fa = struct.unpack("<%df" % n, a)
fb = struct.unpack("<%df" % n, b)
max_abs = max(abs(x - y) for x, y in zip(fa, fb))
a2 = sum(x * x for x in fa)
d2 = sum((x - y) ** 2 for x, y in zip(fa, fb))
rel_frob = math.sqrt(d2 / a2) if a2 > 0 else 0.0
max_val = max(abs(x) for x in fa)
ndiff = sum(1 for x, y in zip(fa, fb) if x != y)
print(f"  n={n} differing={ndiff} max_abs_diff={max_abs:.3e} max_abs_val={max_val:.3e}")
print(f"  relative_frobenius={rel_frob:.3e}")
# The max per-element relative error is inflated by near-zero components, so
# acceptance is on the Frobenius norm, which bounds the whole tensor.
sys.exit(0 if rel_frob < 1e-6 else 1)
PY
}

echo
echo "== e2e reference: world 1, grad-accum 2 =="
rm -f "$INIT" "$SINGLE" "$DDP" "$TMP/ref1.log" "$TMP/ref2.log"
rm -f "$TMP/loss_single_a.txt" "$TMP/loss_single_b.txt"
if ! CUDA_VISIBLE_DEVICES=0 "$BIN" "${COMMON[@]}" --world-size 1 --rank 0 \
        --grad-accum 2 --dump-grads "$SINGLE" --loss-log "$TMP/loss_single_a.txt" >"$TMP/ref1.log" 2>&1; then
    note_fail "reference run exited nonzero (see $TMP/ref1.log)"
fi
if [[ -e "$INIT" ]]; then
    note_fail "world 1 created the rendezvous file $INIT"
fi

echo "== e2e reproducibility: world 1 again, loss log must match =="
if ! CUDA_VISIBLE_DEVICES=0 "$BIN" "${COMMON[@]}" --world-size 1 --rank 0 \
        --grad-accum 2 --loss-log "$TMP/loss_single_b.txt" >"$TMP/ref2.log" 2>&1; then
    note_fail "second reference run exited nonzero (see $TMP/ref2.log)"
fi
if [[ -e "$INIT" ]]; then
    note_fail "world 1 created the rendezvous file $INIT on the second run"
fi
if [[ -f "$TMP/loss_single_a.txt" && -f "$TMP/loss_single_b.txt" ]]; then
    if cmp -s "$TMP/loss_single_a.txt" "$TMP/loss_single_b.txt"; then
        echo "  loss logs byte-identical ($(tr -d '\n' <"$TMP/loss_single_a.txt"))"
    else
        note_fail "world-1 loss logs differ between two identical runs"
    fi
else
    note_fail "world-1 loss log missing"
fi

echo "== e2e distributed: world 2, grad-accum 1 =="
CUDA_VISIBLE_DEVICES=0 NCCL_P2P_DISABLE=1 NCCL_MULTI_RANK_GPU_ENABLE=1 \
    "$BIN" "${COMMON[@]}" --grad-accum 1 --world-size 2 --rank 0 \
    --dist-init-file "$INIT" --dump-grads "$DDP" >"$TMP/ddp0.log" 2>&1 &
PID0=$!
CUDA_VISIBLE_DEVICES=0 NCCL_P2P_DISABLE=1 NCCL_MULTI_RANK_GPU_ENABLE=1 \
    "$BIN" "${COMMON[@]}" --grad-accum 1 --world-size 2 --rank 1 \
    --dist-init-file "$INIT" >"$TMP/ddp1.log" 2>&1 &
PID1=$!
RC0=0
RC1=0
wait "$PID0" || RC0=$?
wait "$PID1" || RC1=$?
[[ $RC0 -eq 0 ]] || note_fail "rank 0 exited $RC0 (see $TMP/ddp0.log)"
[[ $RC1 -eq 0 ]] || note_fail "rank 1 exited $RC1 (see $TMP/ddp1.log)"

if [[ -f "$SINGLE" && -f "$DDP" ]]; then
    if cmp -s "$SINGLE" "$DDP"; then
        echo "  cmp: BIT-IDENTICAL gradient dumps"
    else
        echo "  cmp: dumps differ, falling back to f32 comparison"
        if f32_compare; then
            echo "  f32 verdict: PASS (difference is float-reduction noise, < 1e-6 relative)"
        else
            note_fail "gradient difference exceeds float-reduction noise (>= 1e-6 relative)"
        fi
    fi
else
    note_fail "gradient dump missing (single=$([[ -f $SINGLE ]] && echo yes || echo no), ddp=$([[ -f $DDP ]] && echo yes || echo no))"
fi

echo
if [[ $FAIL -eq 0 ]]; then
    echo "dist_check: PASS"
    exit 0
fi
echo "dist_check: FAIL"
exit 1
