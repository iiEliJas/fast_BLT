import json
import os
import re
import shutil
import site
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

# Cosine horizon in optimizer steps across the whole run. Extending it mid-run
# moves where the cosine sits at the resume step: epoch 2 extends 500000 to
# 750000, which resumes at ~33% of peak lr (1.63e-5) and anneals to 5e-6.
GLOBAL_STEPS = 750000
CALIB_STEPS = 200

# NvidiaTeslaT4 is two T4s. One rank per GPU when the build links NCCL; without
# NCCL the driver falls back to a single process.
DIST_WORLD = 2
DIST_TIMEOUT = 300.0
# Seconds a surviving rank gets between SIGTERM and SIGKILL when its peer fails.
KILL_GRACE = 10
# Bytes per training window (configs/train/simplewiki_30m.yaml sets window: 512).
WINDOW_BYTES = 512

# A checkpoint records the world_size that wrote it and resuming under a
# different one is fatal, because tokens/step and the cosine horizon move.
# The epoch-1 checkpoint predates the field, so the switch does not need it;
# the flag stays True while the run is being switched to two ranks.
ALLOW_WORLD_CHANGE = True

# World-2 T4 calibration: 378.4 ms/step at 30.9M params (E013). 84000 steps is
# 8.83 h of training; with the ~10 min build, restore and end eval a session
# bills under 9.5 h, fitting the 10.5 h left in the current quota week (reset
# 2026-12-19). One epoch is 499,674 windows, i.e. 249,837 world-2 steps;
# GLOBAL_STEPS 750000 completes epoch 2 in three sessions (84000+84000+82000).
STEPS_PER_SESSION = 84000

# Wall-clock safety timeout for the trainer; sessions normally end earlier at
# STEPS_PER_SESSION. The 12-19 December quota window shows the T4x2 session
# bills per wall hour, not per GPU.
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


def nccl_candidates():
    # (include dir, lib dir) pairs in search order: the runtime bundled with the
    # torch wheel under each site-packages root, then /usr/local dist-packages,
    # then the system package and the CUDA toolkit.
    roots = []
    try:
        roots.extend(site.getsitepackages())
    except Exception:
        pass
    pyver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    for prefix in dict.fromkeys((sys.prefix, sys.base_prefix)):
        roots.append(str(Path(prefix) / "lib" / pyver / "site-packages"))
    pairs = [
        (Path(root) / "nvidia" / "nccl" / "include", Path(root) / "nvidia" / "nccl" / "lib")
        for root in dict.fromkeys(roots)
    ]
    for dist in sorted(Path("/usr/local/lib").glob("python*/dist-packages")):
        pairs.append((dist / "nvidia" / "nccl" / "include", dist / "nvidia" / "nccl" / "lib"))
    # Debian's libnccl2 puts nccl.h in /usr/include and the soname in the
    # multiarch lib dir, so those two are a pair.
    system_lib = Path("/usr/lib/x86_64-linux-gnu")
    pairs.append((Path("/usr/include"), system_lib))
    pairs.append((system_lib / "include", system_lib))
    cuda = Path("/usr/local/cuda")
    pairs.append((cuda / "include", cuda / "lib64"))
    pairs.append(
        (cuda / "targets" / "x86_64-linux" / "include", cuda / "targets" / "x86_64-linux" / "lib")
    )
    return pairs


def find_nccl():
    for inc, lib in nccl_candidates():
        header = inc / "nccl.h"
        if not header.is_file():
            continue
        for name in ("libnccl.so.2", "libnccl.so"):
            so = lib / name
            if so.exists():
                return str(inc), str(so)
    return None


_NCCL_PATHS = None
_NCCL_SEARCHED = False


def nccl_paths():
    global _NCCL_PATHS, _NCCL_SEARCHED
    if _NCCL_SEARCHED:
        return _NCCL_PATHS
    _NCCL_SEARCHED = True
    _NCCL_PATHS = find_nccl()
    if _NCCL_PATHS is None:
        searched = ", ".join(dict.fromkeys(str(inc) for inc, _ in nccl_candidates()))
        log(f"[dist] NCCL not found: searched {searched}; falling back to world_size=1")
    else:
        log(f"[dist] NCCL {_NCCL_PATHS[1]} (headers {_NCCL_PATHS[0]})")
    return _NCCL_PATHS


def dist_world():
    return DIST_WORLD if nccl_paths() is not None else 1


def links_nccl(binary):
    try:
        out = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, timeout=30)
    except Exception:
        return False
    return "libnccl" in (out.stdout or "")


def build():
    binary = BUILD / "train_blt_d"
    nccl = nccl_paths()
    if binary.is_file():
        log(f"[build] reusing {binary}")
        if nccl is None or links_nccl(binary):
            return
        log(f"[build] {binary.name} does not link libnccl; rebuilding with USE_NCCL=ON")
        binary.unlink()
    if not (shutil.which("nvcc") or Path("/usr/local/cuda/bin/nvcc").is_file()):
        raise SystemExit("nvcc not found; the Kaggle image does not expose a CUDA toolkit")
    run_checked([sys.executable, "-m", "pip", "install", "-q", "pyyaml", "huggingface_hub"])
    flags = [
        "-DUSE_CUDA=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=75",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if nccl is not None:
        flags.extend(
            ["-DUSE_NCCL=ON", f"-DNCCL_INCLUDE_DIR={nccl[0]}", f"-DNCCL_LIBRARY={nccl[1]}"]
        )
    run_checked(["cmake", "-S", SRC, "-B", BUILD] + flags)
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


def _relay(proc, path, prefix):
    # Kaggle only surfaces the parent's stdout, so each rank's log is tailed
    # into it. The trainer flushes stdout after every report line, so a poll
    # interval is enough to keep the two streams roughly interleaved.
    with open(path, errors="replace") as fh:
        while True:
            line = fh.readline()
            if line:
                log(f"{prefix} {line.rstrip()}")
                continue
            if proc.poll() is not None:
                for rest in fh.read().splitlines():
                    log(f"{prefix} {rest}")
                return
            time.sleep(0.2)


def launch_trainer(argv, world, log_dir=None, timeout=None):
    # One child per rank, each pinned to its own GPU. The rendezvous file is
    # removed first: a stale unique id would make a peer connect to a process
    # that no longer exists.
    log_dir = Path(log_dir) if log_dir is not None else RUN
    log_dir.mkdir(parents=True, exist_ok=True)
    init = RUN / "nccl.id"
    if world > 1:
        # The trainer publishes the unique id before it creates any save
        # directory, and calibration does not pass save_dir, so RUN may not
        # exist yet on the calibration path.
        init.parent.mkdir(parents=True, exist_ok=True)
        init.unlink(missing_ok=True)
    procs = []
    relays = []
    handles = []
    deadline = None if timeout is None else time.monotonic() + timeout
    timed_out = False
    failure = None
    for rank in range(world):
        env = dict(trainer_env())
        # An inherited empty CUDA_VISIBLE_DEVICES hides every device, so set it
        # explicitly per child rather than trusting the parent environment.
        env["CUDA_VISIBLE_DEVICES"] = str(rank)
        cmd = [str(BUILD / "train_blt_d")] + list(argv)
        cmd += ["--world-size", str(world), "--rank", str(rank)]
        if world > 1:
            cmd += ["--dist-init-file", str(init), "--dist-timeout", str(DIST_TIMEOUT)]
        log(f"+ CUDA_VISIBLE_DEVICES={rank} " + " ".join(cmd))
        path = log_dir / f"train_rank{rank}.log"
        handle = open(path, "w")
        handles.append(handle)
        proc = subprocess.Popen(cmd, cwd=str(SRC), env=env, stdout=handle, stderr=subprocess.STDOUT)
        procs.append(proc)
        thread = threading.Thread(target=_relay, args=(proc, path, f"[r{rank}]"), daemon=True)
        thread.start()
        relays.append(thread)
    try:
        while any(proc.poll() is None for proc in procs):
            dead = [i for i, proc in enumerate(procs) if proc.poll() not in (None, 0)]
            if dead:
                # A failed rank leaves its peers blocked in the next all-reduce
                # until --dist-timeout, so stop them now. Keep its own code, not
                # the signal exit of the peers this loop terminates.
                failure = procs[dead[0]].poll()
                log(f"[dist] rank {dead} exited nonzero; stopping the others")
                break
            if deadline is not None and time.monotonic() > deadline:
                log(f"[dist] {timeout}s wall clock reached; stopping")
                timed_out = True
                break
            time.sleep(1.0)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            if proc.poll() is not None:
                continue
            try:
                proc.wait(timeout=KILL_GRACE)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        for thread in relays:
            thread.join(timeout=15)
        for handle in handles:
            handle.close()
    codes = [proc.returncode for proc in procs]
    if timed_out:
        return -9
    if failure is not None:
        log(f"[dist] exit codes {codes}")
        return failure
    if any(code != 0 for code in codes):
        log(f"[dist] exit codes {codes}")
        return next(code for code in codes if code != 0)
    return codes[0]


def _steady_rates(text):
    # The first reports carry NCCL init and warmup, so average the second half.
    rates = [float(v) for v in re.findall(r"B/s\s+([0-9.]+)", text)]
    steps = [float(v) for v in re.findall(r"ms/step\s+([0-9.]+)", text)]
    if not rates:
        return None, None
    steady = rates[len(rates) // 2 :] or rates
    steady_ms = steps[len(steps) // 2 :] or steps
    ms = sum(steady_ms) / len(steady_ms) if steady_ms else 0.0
    return sum(steady) / len(steady), ms


def _calib_run(world):
    argv = trainer_argv(CALIB, CALIB_STEPS, calib=True)
    log_dir = CALIB / f"w{world}"
    code = launch_trainer(argv, world, log_dir=log_dir, timeout=2400)
    text = (log_dir / "train_rank0.log").read_text(errors="replace")
    return code, text


def run_calibration():
    if CALIB.exists():
        shutil.rmtree(CALIB)
    calib_txt = WORK / "calibration.txt"
    calib_txt.write_text("")
    world = dist_world()
    results = {}
    for ws in (1, world) if world > 1 else (1,):
        code, text = _calib_run(ws)
        with open(calib_txt, "a") as fh:
            fh.write(f"== world_size={ws} exit={code} ==\n{text}\n")
        rate, ms = _steady_rates(text)
        results[ws] = (rate, ms, code)
    rate1, ms1, code1 = results[1]
    if rate1 is None:
        shutil.rmtree(CALIB, ignore_errors=True)
        raise SystemExit(f"calibration produced no B/s report at world_size=1 (exit {code1})")
    log(f"[calib] world1: {rate1:.0f} B/s, {ms1:.1f} ms/step")
    chosen = rate1
    chosen_world = 1
    if world > 1:
        rate2, ms2, code2 = results[world]
        if rate2 is None:
            log(f"[calib] world{world} failed (exit {code2}); keeping the world_size=1 numbers")
        else:
            # Ranks run in lockstep, so the group step time is also each rank's
            # step time; the per-rank rate is the aggregate divided by world.
            speedup = rate2 / rate1 if rate1 > 0 else 0.0
            log(
                f"[calib] world{world}: {rate2:.0f} B/s, {ms2:.1f} ms/step, "
                f"speedup {speedup:.2f}x, per-rank {rate2 / world:.0f} B/s, "
                f"per-rank {ms2:.1f} ms/step"
            )
            chosen = rate2
            chosen_world = world
    rate = chosen
    # A step consumes grad_accum * world_size windows (calibration uses
    # grad_accum 1), and rate is aggregate bytes per wall second across ranks.
    steps_per_sec = rate / (chosen_world * WINDOW_BYTES)
    per_session_steps = int(steps_per_sec * TRAIN_SECONDS)
    total_steps = int(steps_per_sec * 59.4 * 3600)
    shutil.rmtree(CALIB, ignore_errors=True)
    log(
        f"[calib] {rate:.0f} B/s -> set STEPS_PER_SESSION={per_session_steps}; "
        f"{total_steps} steps fit in 59.4 wall-hours, so GLOBAL_STEPS={total_steps}"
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
    world = dist_world()
    lock = threading.Lock()
    stop = threading.Event()
    thread = threading.Thread(target=sync_loop, args=(api, token, lock, stop), daemon=True)
    thread.start()
    argv = trainer_argv(RUN, GLOBAL_STEPS, resume=resume, calib=False, stop_step=stop_step)
    if ALLOW_WORLD_CHANGE:
        argv.append("--allow-world-change")
    # A world-2 step consumes two windows, so STEPS_PER_SESSION is derived from
    # the aggregate rate: the same wall clock covers half the steps of world 1.
    log(f"[train] start={start} stop={stop_step} horizon={GLOBAL_STEPS} world={world}")
    rc = 1
    # The timeout is a safety net for the case where no stop step is set; the
    # trainer normally exits on its own and saves a clean final checkpoint.
    try:
        rc = launch_trainer(argv, world, timeout=TRAIN_SECONDS + 1800)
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
        has_dist = "--world-size" in text
        log(
            f"[src] train_args.c {args_src.stat().st_size} B, "
            f"save-dir-static={fixed}, distributed={has_dist}"
        )
        # A dataset version upload can race kernel creation, leaving the
        # previous snapshot mounted (it has no distributed flags). Fail before
        # the ten-minute CUDA build instead of when the binary rejects argv.
        if dist_world() > 1 and not has_dist:
            raise SystemExit(
                "[src] snapshot has no --world-size support: the kernel mounted a stale "
                "dataset version; wait for the dataset version to settle and push again"
            )
    build()
    log(f"[dist] world_size={dist_world()}")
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
