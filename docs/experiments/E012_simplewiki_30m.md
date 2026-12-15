# Simple English Wikipedia at 30.9M Parameters

## Metadata

- **Experiment ID:** E012
- **Title:** Simple English Wikipedia at 30.9M parameters
- **Status:** Checked
- **Date or reporting period:** Report written 2026-12-14; training dates not recorded in the artifacts.
- **Author or contributors:** Not recorded in the artifacts (Kaggle account `elijasmaier`).
- **Related reports, issues, or papers:** Byte Latent Transformer; Fast Byte Latent Transformer.
- **Git commit or release:** Branch `feat/simplewiki-30m`; exact commit not recorded.
- **Configurations and scripts:** `configs/train/simplewiki_30m.yaml`, Kaggle driver `kaggle/kernel/train.py`, corpus prep `fblt/scripts/prep_wikipedia.py`, plots `fblt/scripts/simplewiki_plots.py`.
- **Artifacts:** [`data/E012_simplewiki_30m/eval_curve.csv`](data/E012_simplewiki_30m/eval_curve.csv) (104 rows), [`data/E012_simplewiki_30m/train_monitor.csv`](data/E012_simplewiki_30m/train_monitor.csv) (100 rows), `graphs/simplewiki_30m_quality.png`, `graphs/simplewiki_30m_train_vs_heldout.png`. Checkpoints: HF `iiEliJas/fBLT` (`checkpoints/latest.fblt`, 123,467,449 bytes, plus `latest.fbop`/`latest.json`); dataset `elijasmaier/fblt-simplewiki` v3; kernel `elijasmaier/fblt-30m-train`.

## 1. Research question

How well does a 30.9M-parameter BLT-D train on Simple English Wikipedia within a free-tier GPU
budget, and is the resulting model usable for generation?

## 2. Motivation and hypothesis

The implementation was validated on TinyStories (E006) and short numerics runs (E010, E011), but
not at a scale or on a corpus where byte-level modelling matters. The hypothesis was that ~31M
parameters for one epoch would reach a BPB low enough for coherent text, and that a long run is
feasible on a free tier if training is resumable across quota-limited sessions.

## 3. Experimental design

- Model: BLT-D (diffusion decoder), 30,865,920 parameters, E=512, H=1024, encoder/global/decoder
  layers 2/6/2, cross-attention placement `all`, block size 4, window 512 bytes, fp32.
- Loss: paper loss form, mask-scale 1.0, t-min 0.1, t-warmup-hi 0.25, t-hi-start 0.8, d0 learned.
- Optimizer: AdamW, lr 5e-5, cosine schedule, 2000 warmup steps, min-lr 5e-6, beta 0.9/0.999,
  eps 1e-8, weight decay 0.01, global-norm clip 20000 (measured steady-state maximum), seed 11.
- Data: Simple English Wikipedia dump `20231101.simple`, 241,787 articles, 255.8 MB train /
  13.4 MB held-out, seed-42 shuffle, document boundaries off (flat 512-byte windows, 499,674 per
  epoch). Entropy patching uses a corpus-trained entropy LM at threshold 2.5 nats, measuring
  5.01 bytes/patch on held-out at that threshold (10.67 at 3.0).
- Budget: 500,000 optimizer steps, grad-accum 1 = 256,000,000 bytes, i.e. 1.0 epoch and 8.3 bytes
  per parameter.
- Hardware: one Tesla T4 (15 GiB), fp32, no CUDA graphs. About 0.333 s/step, 1537 B/s, 0.40
  TFLOP/s as reported by the trainer.
- Schedule: Kaggle free tier (30 GPU-h/week, 12 h max session). Nine kernel versions were pushed.
  v1 died at step 4000 (activation arena too small; fixed by raising the scratch arena to 3 GiB)
  and v6 was an aborted notebook conversion. The seven successful sessions covered
  4000 -> 87400 -> 170800 -> 254200 -> 299200 -> 382600 -> 466000 -> 500000, about 46 GPU-hours
  total (500k steps x 0.333 s). Each session restored weights and AdamW state from the HF repo
  and wrote back every 1000 steps or on an hourly sync.
- Schedule integrity: the cosine horizon stayed 500000 in every session; each session used
  `--stop-step` to end early and `--steps` always remained `500000 - start`, so the LR schedule
  was never distorted.
- Metrics: held-out causal BPB and masked accuracy on 500 held-out windows, entropy patching at
  threshold 2.5, no overlap with training; teacher-forced next-byte top-1 measured separately. No
  baseline: no tokenizer-BPE model at matched size or budget.

## 4. Reproduction instructions

```bash
fblt/scripts/prep_wikipedia.py --config 20231101.simple --out-dir data/simplewiki
```

The final (session 9) training command:

```bash
build-cuda/train_blt_d --corpus data/simplewiki/train.bin --steps 34000 --lr 5e-05 \
  --warmup-steps 2000 --lr-schedule cosine --min-lr 5e-06 --seed 11 --backend cuda \
  --embed 512 --hidden 1024 --enc-layers 2 --glob-layers 6 --dec-layers 2 \
  --t-warmup-hi 0.25 --window 512 --entropy-patches --entropy-threshold 2.5 \
  --entropy-lm runs/simplewiki/entropy_lm.fblt --eval-corpus data/simplewiki/heldout.bin \
  --eval-windows 500 --monitor-every 5000 --monitor-windows 48 --eval-every 5000 \
  --save-dir runs/simplewiki_30m --save-every 1000 \
  --load-weights <start>.fblt --load-optim <start>.fbop --start-step 466000 --stop-step 500000 \
  --report-every 500 --cuda-scratch-mb 512 --scratch-mb 3072 --model-mb 2048
```

Held-out evaluation:

```bash
build-cuda/eval_bpb --checkpoint runs/simplewiki-30m/checkpoint_500000.fblt \
  --corpus data/simplewiki/heldout.bin --windows 500 --backend cuda \
  --patcher entropy --entropy-lm runs/simplewiki/entropy_lm.fblt --entropy-threshold 2.5 \
  --block-size 4 --output-json eval.json
```

Environment: one Kaggle Tesla T4 with the GPU image current at run time. Compiler, CUDA toolkit,
and driver versions were not captured, so the exact toolchain is unknown; the reported throughput
is what the trainer printed.

## 5. Results

Held-out causal BPB and masked accuracy over training:

| Steps | Causal BPB | Masked acc |
|---:|---:|---:|
| 50k | 4.8065 | 0.165 |
| 100k | 4.465859 | 0.210 |
| 200k | 4.271305 | 0.260 |
| 300k | 3.713707 | 0.311 |
| 400k | 3.404108 | 0.342 |
| 500k | **3.270212** | **0.359** |

Final masked accuracy is 0.359 (29,384/81,850 cells) at the trainer's timestep sampling (mean t
about 0.41). Session-end evaluations, as BPB / masked accuracy: 87.4k 4.4796/0.202, 170.8k
4.3461/0.242, 254.2k 3.9869/0.290, 299.2k 3.7024/0.312, 382.6k 3.4531/0.340, 466k 3.3046/0.354,
500k 3.2702/0.359.

There was a genuine loss spike around steps 25k-45k; held-out BPB peaked at 6.5547 at 35k before
recovering.

Masked accuracy is protocol-dependent: `eval_bpb` with all cells masked (t=1.0) gives 0.1750,
t=0.7 gives 0.2644, t=0.4 gives 0.3553. The trainer's 0.359 is not comparable to a t=1.0 number.

Teacher-forced next-byte top-1 (clean causal path, 8 windows, 4080 rows): 41.00% overall, 59.40%
(218/367) on patch-final rows, 39.19% on interior rows. Excluding the 2-byte prompt warmup, 41.48%;
per-window spread 31.8-48.2%. Mean probability on the true byte is about 0.104 (2^-3.2702), so the
model ranks correctly far more often than it is confident; the distribution is flat.

Cross-backend agreement: `eval_bpb` on CPU and CUDA matches to all printed digits on 3 windows, and
greedy 64-byte generation is byte-identical on CPU and CUDA (md5 equal).

Reproducing the headline number: `eval_bpb` on `data/simplewiki/heldout.bin` with 500 windows, the
entropy patcher, the entropy LM, and threshold 2.5 gives 3.270212 exactly. Fixed-stride-4 patching
gives 3.449747 (+0.18) because the run trained and evaluated with entropy patching.

Generation quality:

- Greedy (BLT-S) collapses into repetition on every prompt. "The city of" becomes "The city of
  testme Th and th the ser to the second of the see th the compon..."; a second prompt showed the
  same repeating-suffix behaviour.
- Sampling (T=0.8/top-p 0.9, T=0.7/0.9, T=0.9/0.95, with and without repeat penalty or n-gram ban)
  removes the loops but replaces them with invented words; no setting is coherent. With a real
  128-byte held-out article prompt ("Cerro Gordo County is a county in the U.S. state of Iowa. As
  of the 2020 census, the population was 43,127. The county seat is M") the best setting (T=0.7,
  top-p 0.9, repeat penalty 1.15) still invents most content words. Greedy on that prompt cannot
  produce "Iowa", and "Albert Einstein was born in" continues with "1990".

`graphs/simplewiki_30m_quality.png` plots held-out causal BPB (left axis) and masked accuracy
(right axis); the 25k-45k spike points are clamped to the top edge as upward triangles, not
dropped. `graphs/simplewiki_30m_train_vs_heldout.png` compares train-side and held-out BPB; the
final gap is about 0.11 bits/byte (3.160 vs 3.2702).

## 6. Interpretation

Training works as intended: held-out BPB falls from 4.48 at 87k steps to 3.27 at 500k, and the
train/held-out gap stays near 0.11 bits/byte, so one epoch does not overfit. The 25k-45k spike is
best attributed to early diffusion-timestep randomness (t is drawn per window) combined with the
learning-rate warmup ending at 2000 steps; no precise cause is claimed.

The model is a working but undertrained byte predictor. At 41% teacher-forced top-1 and about 10%
mean probability on the true byte, one wrong byte locks the patch and decoder state into an
attractor, which is what the greedy repetition shows; sampling hides the loops without recovering
words the model never learned to prefer. This is a pipeline and scale milestone, not a quality
result, and it should not be presented as a usable text generator. The flat distribution fits
diffusion training that averages over timesteps: the model ranks bytes better than it is confident.

## 7. Limitations and validity threats

- One seed, one corpus, one model size, one epoch; no tokenizer-BPE baseline.
- BPB is corpus-specific and not comparable across datasets.
- T4 only.
- Masked accuracy depends on the timestep sampling protocol (see the t=1.0/0.7/0.4 numbers).
- The teacher-forced audit does not exercise the `trailing_closed` decoder branch.
- Generation quality was assessed qualitatively, without automated metrics.
- Session boundaries and the arena fix introduce small differences from one uninterrupted run.

## 8. Conclusion

A 30.9M-parameter BLT-D reaches 3.2702 held-out causal BPB and 41.0% teacher-forced top-1 after
500k steps (1 epoch, 256 MB) on one T4, in about 46 GPU-hours split across quota-limited sessions.
Resumable, checkpoint-backed training works on a free tier, and CPU/CUDA evaluation agrees. The run
does not establish usability for generation: greedy decoding collapses and sampling invents words
at this scale. The result answers the question for this configuration and seed.

## 9. Follow-up work

- Train the same recipe for more epochs or at a larger size to see whether top-1 and generation
  quality follow BPB.
- Add a tokenizer-BPE baseline at matched parameters and compute.
- Measure generation with automated metrics (repetition rate, copy rate) rather than inspection.
- Run additional seeds to quantify the 25k-45k spike and final-BPB variance.
- Two defects found during verification are being fixed separately on the same branch:
  `--repeat-penalty` and `--no-repeat-ngram` used to switch argmax decoding to temperature-1
  sampling, contradicting `docs/CLI_REFERENCE.md` (fixed in `csrc/core/decode_select.c` with unit
  tests), and `greedy_tf_acc` had a hardcoded 64 MiB host arena that could not load checkpoints
  above about 60 MB (now sized from the checkpoint, with a unit test). A benign pre-existing
  format warning in `csrc/infer.c` (`%d` for a `uint64_t` seed) also remains.
