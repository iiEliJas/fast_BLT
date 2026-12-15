import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

WORK = Path("/kaggle/working")
SRC = WORK / "src"
BUILD = SRC / "build-cuda"
RUN = WORK / "run"
CKPT = RUN / "checkpoints"
CALIB = WORK / "calib"

DATASET = "fblt-simplewiki"
INPUT = Path("/kaggle/input") / DATASET
CONFIG = "configs/train/simplewiki_30m.yaml"

# "calibrate" runs 200 steps and exits so the log shows the T4 step rate.
# Set to "train" for the long sessions.
MODE = "train"

# Total optimizer steps for the whole run; this is also the cosine horizon, so
# it must not change after the first real session.
GLOBAL_STEPS = 500000
CALIB_STEPS = 200

# T4 calibration: 1488 B/s, 335 ms/step at 30.9M params, 5.28 B/patch.
# One epoch is 499,674 windows. This constant bounds a single session; the
# cosine horizon stays GLOBAL_STEPS, so a short session stops early without
# moving the schedule. Anything at or above the remaining steps is clamped at
# the horizon, which is what the final session relies on.
STEPS_PER_SESSION = 40000

# 9 h of training; with the build and the restore a session bills about 9.5
# GPU-hours, so three sessions a week is 28.5 h of the 30 h quota.
TRAIN_SECONDS = 32400
SYNC_SECONDS = 3600
HF_REPO = "iiEliJas/fBLT"
HF_TYPE = "model"


def log(msg):
    print(msg, flush=True)


def run_checked(cmd, **kwargs):
    log("+ " + " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


def resolve_input():
    # The mount path follows the dataset slug, but a stale dataset link shows up
    # as an empty directory, so trust the file over the name.
    global INPUT
    root = Path("/kaggle/input")
    if not root.is_dir():
        return
    hits = list(root.glob("*/train.bin"))
    if not hits:
        hits = list(root.rglob("train.bin"))
    if hits:
        INPUT = hits[0].parent
        log(f"[env] corpus dir {INPUT}")
        return
    log("[env] no train.bin under /kaggle/input; mounted tree:")
    for path in sorted(root.rglob("*"))[:60]:
        log(f"[env]   {path}")


def prepare_source():
    if (SRC / "CMakeLists.txt").is_file():
        return
    SRC.mkdir(parents=True, exist_ok=True)
    # Kaggle extracts archives inside a dataset, so the upload's source.tar.gz
    # shows up as source/ rather than as the archive itself.
    for base in (INPUT / "source", INPUT):
        if (base / "CMakeLists.txt").is_file():
            log(f"[src] copying tree from {base}")
            shutil.copytree(base, SRC, dirs_exist_ok=True)
            return
    archive = INPUT / "source.tar.gz"
    if archive.is_file():
        log(f"[src] extracting {archive}")
        with tarfile.open(archive) as tf:
            try:
                tf.extractall(SRC, filter="data")
            except TypeError:
                tf.extractall(SRC)
        if (SRC / "CMakeLists.txt").is_file():
            return
    found = sorted(p.name for p in INPUT.iterdir()) if INPUT.is_dir() else []
    raise SystemExit(f"source snapshot missing under {INPUT} (mounted: {found})")


def build():
    binary = BUILD / "train_blt_d"
    if binary.is_file():
        log(f"[build] reusing {binary}")
        return
    if not (shutil.which("nvcc") or Path("/usr/local/cuda/bin/nvcc").is_file()):
        raise SystemExit("nvcc not found; the Kaggle image does not expose a CUDA toolkit")
    run_checked([sys.executable, "-m", "pip", "install", "-q", "pyyaml", "huggingface_hub"])
    run_checked(
        [
            "cmake",
            "-S",
            SRC,
            "-B",
            BUILD,
            "-DUSE_CUDA=ON",
            "-DCMAKE_CUDA_ARCHITECTURES=75",
            "-DCMAKE_BUILD_TYPE=Release",
        ]
    )
    run_checked(["cmake", "--build", BUILD, "--target", "train_blt_d", "-j", "4"])
    if not binary.is_file():
        raise SystemExit(f"build finished without {binary}")


def hf_token():
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    # A private dataset is the fallback when the notebook secret service is not
    # reachable, which is the case for a batch run started with `kaggle kernels
    # push`: the secret is only attached to notebooks opened in the editor.
    for path in sorted(Path("/kaggle/input").rglob("hf_token.txt")):
        token = path.read_text().strip()
        if token:
            log(f"[hf] token from {path}")
            return token
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError as exc:
        raise SystemExit(
            "no HF_TOKEN: add hf_token.txt to a private dataset or attach a notebook secret"
        ) from exc
    try:
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as exc:
        raise SystemExit(
            "HF_TOKEN secret unavailable: "
            + repr(exc)[:300]
            + " (attach it in the notebook editor, or publish hf_token.txt as a private dataset)"
        ) from exc


def restore(api, token):
    from huggingface_hub import hf_hub_download

    try:
        meta_path = hf_hub_download(
            HF_REPO, "checkpoints/latest.json", repo_type=HF_TYPE, token=token
        )
    except Exception:
        log("[hf] no checkpoint in the repo; starting from scratch")
        return None
    meta = json.loads(Path(meta_path).read_text())
    step = int(meta["step"])
    CKPT.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, suffix in (("weights", ".fblt"), ("optim", ".fbop")):
        local = hf_hub_download(HF_REPO, meta[key], repo_type=HF_TYPE, token=token)
        dst = CKPT / f"step_{step:06d}{suffix}"
        shutil.copyfile(local, dst)
        out[key] = dst
    log(f"[hf] restored step {step} ({out['weights'].stat().st_size / 1e6:.0f} MB weights)")
    return step, out["weights"], out["optim"]


def newest_pair():
    pointer = CKPT / "latest.txt"
    if not pointer.is_file():
        return None
    weights = Path(pointer.read_text().strip())
    optim = weights.with_suffix(".fbop")
    if weights.is_file() and optim.is_file():
        return weights, optim
    return None


def hf_sync(api, token, lock):
    from huggingface_hub import CommitOperationAdd

    with lock:
        pair = newest_pair()
        if pair is None:
            return
        weights, optim = pair
        step = int(weights.stem.split("_")[1])
        info = {
            "step": step,
            "weights": "checkpoints/latest.fblt",
            "optim": "checkpoints/latest.fbop",
            "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        meta_path = WORK / "latest.json"
        meta_path.write_text(json.dumps(info, indent=2))
        api.create_commit(
            repo_id=HF_REPO,
            repo_type=HF_TYPE,
            token=token,
            operations=[
                CommitOperationAdd("checkpoints/latest.fblt", str(weights)),
                CommitOperationAdd("checkpoints/latest.fbop", str(optim)),
                CommitOperationAdd("checkpoints/latest.json", str(meta_path)),
            ],
            commit_message=f"checkpoint step {step}",
        )
        log(f"[hf] uploaded step {step}")
        # Keep the newest pair locally and drop everything older: 370 MB per
        # checkpoint would fill the 20 GB working volume otherwise.
        for pattern in ("step_*.fblt", "best_*.fblt"):
            for old in sorted(CKPT.glob(pattern))[:-2]:
                old.unlink(missing_ok=True)
                old.with_suffix(".fbop").unlink(missing_ok=True)


def sync_loop(api, token, lock, stop):
    while not stop.wait(SYNC_SECONDS):
        try:
            hf_sync(api, token, lock)
        except Exception as exc:
            log(f"[hf] sync failed: {exc}")


def trainer_argv(save_dir, horizon, resume=None, calib=False, stop_step=None):
    sys.path.insert(0, str(SRC))
    from fblt._config import TrainConfig, load_config

    cfg = load_config(TrainConfig, str(SRC / CONFIG))
    cfg.backend = "cuda"
    cfg.corpus = str(INPUT / "train.bin")
    cfg.eval_corpus = str(INPUT / "heldout.bin")
    cfg.entropy_lm = str(INPUT / "entropy_lm.fblt")
    # The 1 GiB activation arena is a data-dependent peak; step 4000 exceeded it
    # by ~1 MiB. A T4 has 15 GiB, so 3 GiB of headroom is cheap insurance.
    cfg.scratch_mb = 3072
    cfg.save_dir = str(save_dir)
    # --steps is counted from the start step and doubles as the cosine horizon,
    # so a resumed session gets the remainder, not the whole horizon again.
    start = resume[0] if resume is not None else 0
    cfg.steps = max(1, horizon - start)
    cfg.save_every = 1000
    if calib:
        # No checkpoint at all: calibration only needs the step rate, and a
        # 370 MB final save would add half a minute to every push.
        cfg.save_dir = None
        cfg.save_every = 0
        cfg.warmup_steps = 20
        cfg.eval_every = 0
        cfg.monitor_every = 0
        cfg.report_every = 50
    else:
        # Best-checkpoint paths without a %d, so each improvement overwrites one
        # file instead of leaving a 370 MB pair behind per eval.
        cfg.save_best = str(Path(save_dir) / "checkpoints" / "best.fblt")
        cfg.save_best_optim = str(Path(save_dir) / "checkpoints" / "best.fbop")
    if resume is not None:
        step, weights, optim = resume
        cfg.load_weights = str(weights)
        cfg.load_optim = str(optim)
        cfg.start_step = step
    if stop_step is not None:
        cfg.stop_step = stop_step
    return cfg.to_argv()


def trainer_env():
    env = dict(os.environ)
    env["FBLT_BIN_DIR"] = str(BUILD)
    return env


def run_calibration():
    if CALIB.exists():
        shutil.rmtree(CALIB)
    argv = trainer_argv(CALIB, CALIB_STEPS, calib=True)
    cmd = [str(BUILD / "train_blt_d")] + argv
    log("+ " + " ".join(cmd))
    proc = subprocess.run(
        cmd, cwd=str(SRC), env=trainer_env(), capture_output=True, text=True, timeout=2400
    )
    text = (proc.stdout or "") + (proc.stderr or "")
    log(text)
    (WORK / "calibration.txt").write_text(text)
    shutil.rmtree(CALIB, ignore_errors=True)
    if proc.returncode != 0:
        raise SystemExit(f"calibration exited with {proc.returncode}")
    rates = [float(v) for v in re.findall(r"B/s\s+([0-9.]+)", text)]
    if not rates:
        raise SystemExit("calibration produced no B/s report")
    steady = rates[len(rates) // 2 :] or rates
    rate = sum(steady) / len(steady)
    per_session_steps = int(rate * TRAIN_SECONDS / 512)
    total_steps = int(rate * 59.4 * 3600 / 512)
    log(
        f"[calib] {rate:.0f} B/s -> set STEPS_PER_SESSION={per_session_steps}; "
        f"{total_steps} steps fit in 59.4 GPU-hours, so GLOBAL_STEPS={total_steps}"
    )


def run_training(resume):
    token = hf_token()
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    if resume is None:
        resume = restore(api, token)
    start = resume[0] if resume is not None else 0
    if start >= GLOBAL_STEPS:
        log(f"[train] checkpoint step {start} already at horizon {GLOBAL_STEPS}; nothing to do")
        return
    stop_step = None
    if STEPS_PER_SESSION > 0:
        stop_step = min(GLOBAL_STEPS, start + STEPS_PER_SESSION)
    lock = threading.Lock()
    stop = threading.Event()
    thread = threading.Thread(target=sync_loop, args=(api, token, lock, stop), daemon=True)
    thread.start()
    argv = trainer_argv(RUN, GLOBAL_STEPS, resume=resume, calib=False, stop_step=stop_step)
    cmd = [str(BUILD / "train_blt_d")] + argv
    log(f"[train] start={start} stop={stop_step} horizon={GLOBAL_STEPS}")
    log("+ " + " ".join(cmd))
    # The timeout is a safety net for the case where no stop step is set; the
    # trainer normally exits on its own and saves a clean final checkpoint.
    try:
        try:
            rc = subprocess.run(
                cmd, cwd=str(SRC), env=trainer_env(), timeout=TRAIN_SECONDS + 1800
            ).returncode
        except subprocess.TimeoutExpired:
            log(f"[train] {TRAIN_SECONDS + 1800}s wall clock reached; stopping")
            rc = -9
    finally:
        stop.set()
        thread.join(timeout=120)
        hf_sync(api, token, lock)
    log(f"[train] exit {rc}")


def preflight_hf():
    token = hf_token()
    try:
        from huggingface_hub import HfApi
    except ImportError:
        run_checked([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
        from huggingface_hub import HfApi

    # Fail before the ten-minute build if the token cannot write checkpoints.
    try:
        HfApi(token=token).auth_check(HF_REPO, repo_type=HF_TYPE)
    except Exception as exc:
        raise SystemExit(f"HF_TOKEN cannot write to {HF_REPO}: {exc}") from exc
    log(f"[hf] token has write access to {HF_REPO}")


def main():
    log(f"[env] mode={MODE} python={sys.version.split()[0]} input={INPUT}")
    resolve_input()
    if INPUT.is_dir():
        log("[env] mounted: " + ", ".join(sorted(p.name for p in INPUT.iterdir())[:20]))
    if MODE in ("train", "preflight"):
        preflight_hf()
    if MODE == "preflight":
        log("[preflight] done; skipping the build")
        return
    for probe in (
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        ["nvcc", "--version"],
        ["cmake", "--version"],
    ):
        try:
            out = subprocess.run(probe, capture_output=True, text=True, timeout=30)
            log((out.stdout or out.stderr).strip())
        except Exception as exc:
            log(f"[env] {probe[0]}: {exc}")
    prepare_source()
    args_src = SRC / "csrc" / "train_args.c"
    if args_src.is_file():
        text = args_src.read_text(errors="ignore")
        fixed = "static char save_dir_paths" in text
        log(f"[src] train_args.c {args_src.stat().st_size} B, save-dir-static={fixed}")
    build()
    if MODE == "calibrate":
        run_calibration()
    elif MODE == "train":
        if STEPS_PER_SESSION <= 0:
            raise SystemExit("set STEPS_PER_SESSION from calibration.txt before MODE = 'train'")
        run_training(None)
    else:
        raise SystemExit(f"unknown MODE {MODE!r}")


if __name__ == "__main__":
    main()
