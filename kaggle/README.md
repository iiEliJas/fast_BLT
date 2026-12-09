# Kaggle runner for the 30.9M Simple Wiki run

Kaggle gives free T4 x2 sessions capped at 12 h and 30 GPU-hours per week. There is no
public API for an interactive session, but the Kaggle CLI can push a **batch run**
("Save & Run All") from a terminal, stream its logs, and download its output. That is what
this kit uses: every push is a fresh session that builds the trainer, resumes from the
latest checkpoint on the Hugging Face Hub, trains for a fixed step budget, and exits on its
own well before the 12 h cap.

```
local terminal                     Kaggle batch session                 Hugging Face
--------------                     --------------------                 ------------
prepare.sh  ->  dataset  ------>   /kaggle/input/fblt-simplewiki
push.sh     ->  script kernel --->  build csrc -> train_blt_d
                                    restore latest checkpoint  <-------  iiEliJas/fBLT
                                    train 9 h, sync hourly   --------->  checkpoints/latest.*
kaggle kernels logs -f             clean exit, final checkpoint
kaggle kernels output              calibration.txt, run/metrics.jsonl
```

## One-time setup

1. Install the CLI. `uv` already ships on this machine:

   ```bash
   uv tool install kaggle --with six
   ```

   The `--with six` is required: the 2.2.5 package metadata omits `six`, and the CLI
   crashes on import without it.

2. Authenticate with Kaggle. The OAuth flow is the least error-prone:

   ```bash
   kaggle auth login
   kaggle config view          # shows the username to export
   export KAGGLE_USERNAME=<your-kaggle-username>
   ```

   `kaggle auth login` opens a browser once. The token is cached in `~/.kaggle`.
   `kaggle quota` prints the remaining GPU hours; check it before a push.

3. Create a write-scoped Hugging Face token. The token on this machine is read-only
   (`displayName: blt`, `role: read`), which is enough to pull the final weights but not to
   upload checkpoints. Create a token at <https://huggingface.co/settings/tokens> with
   write access to `iiEliJas/fBLT`.

4. Give the kernel that token. Notebook secrets do **not** work for a kernel started with
   `kaggle kernels push`: the secret is attached per notebook in the editor, and
   `UserSecretsClient` fails with a `ConnectionError` in a batch run that was never opened
   there. Publish it as a private dataset instead:

   ```bash
   mkdir -p kaggle/secret
   printf '%s' 'hf_...' > kaggle/secret/hf_token.txt
   ./kaggle/upload_secret.sh
   ./kaggle/push.sh --dataset
   ```

   `kaggle/secret/` is gitignored and the dataset is private to the account. The kernel
   reads `hf_token.txt` from the mount and falls back to `HF_TOKEN` from the environment or
   a notebook secret if one is ever attached.

5. Stage and upload the dataset, then create the kernel without running it:

   ```bash
   ./kaggle/prepare.sh
   ./kaggle/push.sh --no-run
   ```

   `prepare.sh` builds `build/kaggle-dataset/` (about 260 MB) from `data/simplewiki/` and
   `runs/simplewiki/entropy_lm.fblt`, plus a `source.tar.gz` produced by `git archive
   HEAD`. `push.sh` creates the dataset on the first call, pushes the kernel without
   running it, and never re-uploads the 260 MB unless you ask for it. Commit source
   changes first, or the archived tree will be stale; after a commit, stage and upload
   again with `./kaggle/prepare.sh && ./kaggle/push.sh --dataset`.

   | Flag | Effect |
   |------|--------|
   | (none) | Push a new kernel version and run it; leave the dataset version alone |
   | `--dataset` | Also stage a new dataset version (needed after any source or corpus change) |
   | `--no-run` | Create the kernel version without executing it |

   `KAGGLE_TIMEOUT` (seconds, default `43200`) caps the batch run; use
   `KAGGLE_TIMEOUT=3600` for the calibration push, which needs about 20 minutes.

## First push: calibration

Leave `MODE = "calibrate"` in `kaggle/kernel/train.py` and push:

```bash
./kaggle/push.sh
kaggle kernels logs -f "$KAGGLE_USERNAME/fblt-30m-train"
```

This builds `train_blt_d` for `sm_75`, runs 200 steps at the real shape, and writes
`calibration.txt` with the T4 `B/s`. It costs roughly 20 minutes of the weekly quota
(build included) and writes no checkpoint. Measured on 2026-12-08 (CUDA 13.0,
CMake 3.31.10, 30.87M params):

```
step 200/200  avg_loss 3127.78  ms/step 350.7  B/s 1459.9  ~0.38 TFLOP/s
RESULT ... causal_bpb=4.8242 masked_acc=0.099 params=30865920 device=Tesla T4
[calib] 1488 B/s -> set STEPS_PER_SESSION=94149; 621388 steps fit in 59.4 GPU-hours
```

1488 B/s is 335 ms/step, slightly faster than the RTX 4060's 370 ms, and a full
epoch (499,674 windows) costs about 47 h of compute.

Copy both numbers into `kaggle/kernel/train.py`:

| Constant | Meaning |
|----------|---------|
| `GLOBAL_STEPS` | Cosine schedule horizon for the whole run. Change it only before the first real session; changing it later rescales the LR curve. |
| `STEPS_PER_SESSION` | Steps per push. The trainer receives `--stop-step resume_step + STEPS_PER_SESSION`, so it ends cleanly with a final checkpoint instead of being killed. |

`--steps` stays the full horizon on every session (`--stop-step` is the early exit), which
keeps the cosine identical to an uninterrupted run. If the T4 is slower than the RTX 4060,
a full epoch (500k steps) may not fit; pick the largest `GLOBAL_STEPS` the budget covers.

## Long-run loop

Set `MODE = "train"`, then push once per session:

```bash
./kaggle/push.sh
kaggle kernels logs -f "$KAGGLE_USERNAME/fblt-30m-train"
```

Each session:

- rebuilds in `build-cuda/` (roughly 10 minutes on the 4-core VM),
- pulls `checkpoints/latest.fblt` / `latest.fbop` / `latest.json` from the Hub,
- trains until the step budget is spent; the trainer writes a final checkpoint and the
  held-out BPB, then exits. `TRAIN_SECONDS + 1800` is only a safety net for a hung run,
- uploads the newest checkpoint every `SYNC_SECONDS = 3600` (1 h) and keeps the two newest
  local pairs so `/kaggle/working` stays small. A 1 h interval loses at most an hour if the
  VM is preempted and adds about 3.3 GB of Hub history per session; drop it to 1800 for a
  tighter window and twice the history.

This run uses `STEPS_PER_SESSION = 83400`, so six sessions cover the 500k horizon at
about 8.5 h billed each (7.8 h of steps plus the build and restore). That is roughly 50
GPU-hours, or two weeks at three sessions a week. `TRAIN_SECONDS = 32400` stays as the
idle-safety timeout; the step budget is what normally ends a session.

Check progress without streaming:

```bash
kaggle kernels status "$KAGGLE_USERNAME/fblt-30m-train"
kaggle kernels output "$KAGGLE_USERNAME/fblt-30m-train" -p build/kernel-out -o \
  --file-pattern '.*(calibration|metrics|resolved_config).*'
```

`kaggle kernels logs` only shows the latest version, so pull `calibration.txt` from the
output of the calibration push before pushing the training version.

## Where the checkpoints live

`iiEliJas/fBLT` (private model repo), fixed paths:

- `checkpoints/latest.fblt` — weights, overwritten each sync
- `checkpoints/latest.fbop` — AdamW moments, overwritten each sync
- `checkpoints/latest.json` — `{"step": N, "weights": ..., "optim": ..., "updated": ...}`

On the VM, `run/checkpoints/` keeps `step_NNNNNN.fblt` + `.fbop` (two newest) plus a single
`best.fblt` + `best.fbop` that each eval improvement overwrites. The best files use fixed
paths on purpose: the trainer's default `best_%06d` template leaves a 370 MB pair behind on
every improvement, which fills the 20 GB working volume over a long session.

Every sync is a new commit, so the LFS history grows by roughly 370 MB per hour. Six
sessions is about 20 GB of history. That is within the Hub's per-repo guidance but worth
pruning by recreating the repo (or deleting old revisions) if it becomes a nuisance.

If the Hub upload fails, the newest checkpoints are still in `/kaggle/working` and land in
the batch output; `kaggle kernels output` can retrieve them.

## Resuming by hand

The kernel restores automatically. To run a session from this machine (for example after
pulling the final checkpoint), download the three files and point the trainer at them:

```bash
build-cuda/train_blt_d --corpus data/simplewiki/train.bin --backend cuda \
  --load-weights latest.fblt --load-optim latest.fbop --start-step <N> \
  --steps <horizon - N> --stop-step <N + session steps> \
  [remaining flags from configs/train/simplewiki_30m.yaml]
```

`--load-optim` requires `--load-weights`; `--start-step` overrides the step stored in the
optimizer snapshot, and `--steps` counts from there.

## Files

| Path | Purpose |
|------|---------|
| `kaggle/dataset/dataset-metadata.json` | Kaggle dataset metadata (`__KAGGLE_USER__` is substituted by the scripts) |
| `kaggle/kernel/kernel-metadata.json` | Script-kernel metadata: T4, internet on, dataset source |
| `kaggle/kernel/train.py` | Session driver: build, restore, calibrate/train, HF sync |
| `kaggle/prepare.sh` | Stage `build/kaggle-dataset/` from the local corpus and a tracked source snapshot |
| `kaggle/push.sh` | Create/version the dataset, then push the kernel and print its status |
| `kaggle/upload_secret.sh` | Publish `kaggle/secret/hf_token.txt` as the private `fblt-secrets` dataset |
