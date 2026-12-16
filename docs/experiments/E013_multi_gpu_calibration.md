# E013: Multi-GPU data-parallel calibration on 2×T4

## Metadata

- **Experiment ID:** E013
- **Title:** Multi-GPU NCCL data-parallel speedup and equivalence at the 30.9M config
- **Status:** Checked
- **Date:** 2026-12-16
- **Related reports:** [E012](E012_simplewiki_30m.md) (same model and data), [MULTI_GPU.md](../../MULTI_GPU.md)
- **Git commit:** `966985a` (kernel v11)
- **Configurations and scripts:** `kaggle/kernel/train.py` (`MODE = "calibrate"`, 200 steps,
  `configs/train/simplewiki_30m.yaml`), `scripts/dist_check.sh`
- **Artifacts:** calibration console output captured in the kernel run; 200-step held-out eval
  is in each rank-0 log (`RESULT` line)

## 1. Research question

How much wall-clock speedup does two-process data-parallel training over NCCL give at the
30.9M-parameter SimpleWiki config on a 2×T4 session, and do the loss and held-out metrics stay
comparable to the single-process run?

## 2. Motivation and hypothesis

The 30M SimpleWiki sessions ran on one T4 with the second GPU idle. Because the engine has no
device dimension, the distributed implementation runs one process per GPU and all-reduces the
95 gradient tensors (123,463,680 bytes) per optimizer step. From the measured 335 ms step and a
13–15 ms collective estimate the expected speedup was ~1.85–1.9x.

## 3. Experimental design

- **Task:** 200-step training from scratch on `data/simplewiki/train.bin` (499,674 windows),
  evaluated on 500 windows of `heldout.bin`.
- **Model:** BLT-D, embed 512, hidden 1024, enc/glob/dec 2/6/2, window 512, B=4, entropy
  patching with threshold 2.5 and the trained entropy LM, 30,865,920 parameters.
- **Optimizer:** AdamW, lr 5e-5 cosine to 5e-6, warmup 20, seed 11.
- **Compared:** `world_size=1, grad_accum=1` (one rank, one window per step) and
  `world_size=2, grad_accum=1` (two ranks, two windows per step). Both were run sequentially in
  the same Kaggle kernel session on the session's two T4s.
- **Measured:** trainer-reported `ms/step` and `B/s` (window-512 bytes per wall second, averaged
  over the second half of the run), and the final 500-window causal BPB / masked accuracy.

## 4. Reproduction instructions

Set `MODE = "calibrate"` in `kaggle/kernel/train.py`, stage the dataset with
`kaggle/prepare.sh` (source snapshot from `git archive HEAD`), and push with
`kaggle/push.sh --dataset --accelerator NvidiaTeslaT4` (this run used `KAGGLE_TIMEOUT=3600`).
The driver runs 200 steps at world 1, then 200 steps at world 2, and parses rank-0 reports.
Environment: Kaggle T4×2 image, CUDA 13.0, system gcc 13.3.0, NCCL from the torch wheel
(`/usr/local/lib/python3.13/dist-packages/nvidia/nccl/lib/libnccl.so.2`).

Correctness of the reduction itself is covered by `scripts/dist_check.sh`, which compares the
world-1/grad-accum-2 and world-2/grad-accum-1 gradient dumps and reports them byte-identical on
a single RTX 4060.

## 5. Results

| world_size | ms/step | aggregate B/s | per-rank B/s | speedup | causal BPB | masked acc |
|-----------:|--------:|--------------:|-------------:|--------:|-----------:|-----------:|
| 1 | 334.2 | 1532 | 1532 | 1.00x | 4.8147 | 0.099 |
| 2 | 378.4 | 2707 | 1353 | 1.77x | 4.8216 | 0.099 |

Per-step wall time increased by 44.2 ms when adding the second GPU (334.2 → 378.4 ms). The
per-rank `avg_loss` reported at step 200 (average of the step 151–200 report window) was 3129.0
for world 1 and 3080.8 for world 2. Eval used 81,850 masked tokens in both cases.

## 6. Interpretation

The per-rank compute is unchanged, so the step time is `334 ms + collective`. The measured
collective is ~44 ms for 123.46 MB, not the ~13–15 ms estimated before the session. At 0.885
effective per-rank throughput the speedup is 1.77x rather than ~1.9x.

The per-rank throughput drops from `1532 B/s` to `1353 B/s`, but Kaggle counts the
T4×2 session per wall hour, not per GPU. In the 12–19 December quota window the three world-1
sessions of E012 (with hourly saves between 2026-12-12 23:42 and 2026-12-14 01:57) account for
about 20 h of wall time, and `kaggle quota` reports 19.5 h used. So the speedup is also a quota
gain: two ranks deliver ~1.77x tokens per quota hour, while the per-rank GPU throughput is the
only figure that drops (~11.7%).

The loss and eval differences are consistent with the training difference: at step 200 the
world-2 run has consumed twice the windows and processed a different batch order, so the
metrics are not expected to be identical. Both runs produce finite losses and the same masked
accuracy to three decimals; the byte-identical gradient check establishes numerical
equivalence at the step level.

## 7. Limitations and validity threats

- One session, 200 steps, one seed; no repeats and no error bars.
- Only two ranks were tested; no 4- or 8-GPU behaviour is established.
- The two rates come from separate 200-step runs within the same session, and the first reports
  include CUDA build/warm-up; the parser averages the second half only.
- No NCCL environment tuning was applied; the 44 ms collective may improve with topology or
  buffer configuration.
- The loss comparison is confounded by the doubled batch composition per step.
- The quota-billing basis (per wall hour, not per GPU) is inferred from one quota window and
  the session timestamp history, not from official Kaggle documentation.

## 8. Conclusion

Two-process NCCL data parallelism works end-to-end on a Kaggle 2×T4 session and gives a 1.77x
wall-clock speedup over the previous single-process setup at the 30.9M config (per-rank 1353 B/s
vs 1532 B/s). Step-level gradient equivalence is separately verified byte-identically. The
larger-than-estimated all-reduce cost is the main gap from ideal scaling.

## 9. Follow-up work

- Reduce the collective cost: replace the 95 per-tensor collectives with one dense-span
  all-reduce, and consider overlapping the reduction with the backward pass.
- Re-measure at 4+ ranks and with a matched-token loss comparison before changing any training
  defaults.
- Future quota-limited runs should use two ranks where the run admits it: the 1.77x wall-clock
  gain is also a 1.77x gain in tokens per quota hour (see Interpretation).
