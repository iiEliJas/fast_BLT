"""End-to-end checks for the checkpoint metadata written by train_blt_d.

These drive the real trainer so the assertions cover the same code path that
writes production saves, and are skipped when the binary or the sample corpus
is absent so the plain Python job still collects the module cleanly.
"""

import os
import subprocess
from pathlib import Path

import pytest

from fblt._checkpoint import best_checkpoint, read_meta

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = Path(os.environ.get("FBLT_BUILD_DIR", REPO_ROOT / "build"))
_CANDIDATES = [BUILD_DIR / "train_blt_d", BUILD_DIR / "train_blt_d.exe"]
TRAIN = next((p for p in _CANDIDATES if p.is_file()), _CANDIDATES[0])
CORPUS = REPO_ROOT / "data" / "train.bin"

pytestmark = pytest.mark.skipif(
    not TRAIN.is_file() or not CORPUS.is_file(),
    reason=f"train_blt_d or {CORPUS} is missing",
)

WINDOW = 32
GRAD_ACCUM = 2
STEPS = 2


def run_train(args, timeout=300):
    proc = subprocess.run(
        [str(TRAIN), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert proc.returncode == 0, (
        f"train_blt_d failed ({proc.returncode})\n"
        f"command: {TRAIN} {' '.join(args)}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    return proc


def base_args(save_dir, window=WINDOW):
    return [
        "--backend",
        "cpu",
        "--corpus",
        str(CORPUS),
        "--window",
        str(window),
        "--embed",
        "16",
        "--hidden",
        "32",
        "--layers",
        "1",
        "--block-size",
        "4",
        "--save-dir",
        str(save_dir),
        "--report-every",
        "1000",
    ]


def test_metadata_records_dataloader_and_loop_state(tmp_path):
    save_dir = tmp_path / "run"
    run_train(
        base_args(save_dir)
        + ["--steps", str(STEPS), "--grad-accum", str(GRAD_ACCUM), "--save-every", "1"]
    )

    meta = read_meta(str(save_dir / "checkpoints" / f"step_{STEPS:06d}.fblt"))
    assert meta["format"] == "fblt-checkpoint"
    assert meta["format_version"] == 2

    config = meta["config"]
    assert config["config_version"] == 1
    assert config["window"] == WINDOW
    assert config["block_size"] == 4

    training = meta["training"]
    assert training["step"] == STEPS
    assert training["grad_accum"] == GRAD_ACCUM
    assert training["lr_schedule"] in ("step", "cosine")
    assert training["base_lr"] > 0
    assert isinstance(training["wall_clock_start"], int)
    assert training["wall_clock_start"] > 1_600_000_000

    dataloader = training["dataloader"]
    assert dataloader["window"] == WINDOW
    num_windows = dataloader["num_windows"]
    assert num_windows > 0

    data_step = STEPS * GRAD_ACCUM
    assert training["tokens_consumed"] == data_step * WINDOW
    assert dataloader["epoch"] == data_step // num_windows
    assert dataloader["window_index"] == data_step % num_windows


def test_best_checkpoint_records_the_winning_metric(tmp_path):
    save_dir = tmp_path / "run"
    checkpoints = save_dir / "checkpoints"
    run_train(
        base_args(save_dir)
        + [
            "--steps",
            "1",
            "--save-every",
            "1",
            "--eval-corpus",
            str(REPO_ROOT / "data" / "heldout.bin"),
            "--eval-every",
            "1",
            "--eval-windows",
            "1",
            "--save-best",
            str(checkpoints / "best_%06d.fblt"),
        ]
    )

    best = checkpoints / "best_000001.fblt"
    assert best.is_file()
    metric = read_meta(str(best))["training"]["best_metric"]
    assert metric["name"] == "causal_bpb"
    assert metric["step"] == 1

    # Drop the pointer so the lookup has to read the metadata, which is where
    # the winner is recorded. A plain step save carries no best_metric.
    (checkpoints / "best.txt").unlink()
    assert Path(best_checkpoint(str(save_dir))) == best


def test_resume_warns_when_dataloader_shape_changed(tmp_path):
    save_dir = tmp_path / "run"
    run_train(
        base_args(save_dir) + ["--steps", "2", "--grad-accum", str(GRAD_ACCUM), "--save-every", "1"]
    )

    proc = run_train(base_args(save_dir, window=16) + ["--steps", "1", "--resume", "auto"])
    assert "dataloader num_windows=" in proc.stderr
    assert "not comparable" in proc.stderr
    assert "resumed tokens_consumed=" in proc.stdout
