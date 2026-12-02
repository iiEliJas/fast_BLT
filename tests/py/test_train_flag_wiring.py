"""Checks that flags the CLI advertises actually reach the code they name.

Both flags here were parsed into the argument struct and then ignored: the
trainer accepted them, printed nothing, and ran the default path. They are
skipped when the trainer has not been built.
"""

import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = Path(os.environ.get("FBLT_BUILD_DIR", REPO_ROOT / "build"))
_CANDIDATES = [BUILD_DIR / "train_blt_d", BUILD_DIR / "train_blt_d.exe"]
TRAIN = next((p for p in _CANDIDATES if p.is_file()), _CANDIDATES[0])

pytestmark = pytest.mark.skipif(not TRAIN.is_file(), reason=f"train_blt_d is not built at {TRAIN}")


def write_corpus(path, size=960):
    path.write_bytes(bytes((i * 37 + (i // 7) * 11) & 0xFF for i in range(size)))


def run(args, timeout=300):
    return subprocess.run(
        [str(TRAIN), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def shape_args(corpus):
    return [
        "--corpus",
        str(corpus),
        "--backend",
        "cpu",
        "--diffusion",
        "1",
        "--embed",
        "128",
        "--hidden",
        "256",
        "--layers",
        "2",
        "--block-size",
        "4",
        "--window",
        "32",
        "--seed",
        "7",
        "--monitor-every",
        "100000",
        "--report-every",
        "100",
        "--steps",
        "1",
    ]


def test_flash_attn_is_rejected_on_cpu(tmp_path):
    corpus = tmp_path / "corpus.bin"
    write_corpus(corpus)

    proc = run([*shape_args(corpus), "--flash-attn"])

    assert proc.returncode != 0
    assert "--flash-attn" in proc.stderr
    assert "cuda" in proc.stderr.lower()


def test_model_mb_sizes_the_model_arena(tmp_path):
    corpus = tmp_path / "corpus.bin"
    write_corpus(corpus)

    # This shape needs more than 1 MB for weights plus gradients.
    too_small = run([*shape_args(corpus), "--model-mb", "1"])
    assert too_small.returncode != 0
    assert "arena" in too_small.stderr.lower()

    # The default CPU arena (64 MB) holds the same model.
    default = run(shape_args(corpus))
    assert default.returncode == 0, default.stderr
