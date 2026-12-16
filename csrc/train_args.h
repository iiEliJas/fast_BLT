#ifndef BLT_TRAIN_ARGS_H
#define BLT_TRAIN_ARGS_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include <stdint.h>

#include "core/dtype.h"

#define BLT_TRAIN_LR_DECAY_MAX 16

// --resume modes. 0 leaves checkpoint resumption off.
#define BLT_RESUME_OFF 0
#define BLT_RESUME_AUTO 1
#define BLT_RESUME_LATEST 2
#define BLT_RESUME_BEST 3

#define BLT_TRAIN_PATH_MAX 4096

typedef struct {
    const char *corpus_path;
    size_t steps;
    float lr;
    size_t block_size;
    size_t window;
    size_t grad_accum;
    size_t embed;
    size_t hidden;
    size_t layers;
    int d0_learned;
    uint64_t seed;
    size_t report_every;
    int diffusion;
    const char *eval_path;
    size_t eval_windows;
    const char *save_path;
    size_t save_every;
    const char *save_best_path;
    int best_metric; // 0 = causal_bpb (min), 1 = masked_acc (max)
    const char *save_best_optim_path;
    const char *load_path;
    const char *save_optim_path;
    const char *load_optim_path;
    // --save-dir seeds save_path / save_optim_path / save_best_path /
    // save_best_optim_path when the explicit flags are absent. The generated
    // templates live in process-static storage (train_args.c) so no pointer
    // refers to argv or to a buffer that dies with parse_args: args_t is
    // returned by value, and gcc may copy it out of a temporary.
    const char *save_dir;
    int resume_mode;
    size_t start_step;
    int start_step_given;
    size_t stop_step;
    int stop_step_given;
    size_t eval_skip;
    size_t monitor_every;
    size_t monitor_windows;
    float t_min;
    int lr_decay;
    size_t lr_decay_steps[BLT_TRAIN_LR_DECAY_MAX];
    int lr_decay_count;
    float lr_decay_factor;
    size_t warmup_steps;
    int lr_schedule; // 0 = step decay, 1 = cosine
    float min_lr;    // < 0 = default to lr * 0.1
    int lr_schedule_given;
    size_t mask_warmup;
    float mask_scale;
    float last_row_scale;
    int mask_loss_norm; // 1 = L_mask is a per-token mean over masked cells
    int paper_loss;     // 1 = paper-exact loss: L_clean is a SUM (Eq. 5), L_mask a SUM (Eq. 6)
    const char *train_entlm;
    const char *entropy_lm;
    size_t mask_late_step;
    float mask_late_scale;
    int entropy_patches;
    // Global entropy threshold in nats for --entropy-patches segmentation.
    // Corpus- and entropy-LM-specific: the patch split is H(x_i) > this value,
    // so a lower threshold yields shorter patches. 3.0 matches TinyStories.
    float entropy_threshold;
    int use_cuda;
    size_t enc_layers;
    size_t glob_layers;
    size_t dec_layers;
    int cross_last;
    float t_warmup_frac;
    float t_hi_start;
    int optimizer;
    float beta1;
    float beta2;
    float eps;
    float weight_decay;
    int weight_decay_norms;
    float max_norm;
    const char *grad_norm_log;
    const char *update_norm_log;
    const char *component_norm_log;
    const char *activation_dump_log;
    const char *batch_log;
    size_t eval_every;
    const char *loss_log;
    const char *metrics_log;
    int deterministic;
    // Matmul dtype: FP32 (no shadows), BF16, FP16, or FP8 (E4M3/E5M2). Masters,
    // optimizer state, gradients and activations stay FP32 in every mode.
    blt_dtype mixed_dtype;
    // Selects the FP8 encoding when mixed_dtype is an FP8 dtype.
    int fp8_e5m2;
    // Whether --fp8-format was passed at all, so the trainer can reject it
    // next to a non-FP8 dtype instead of silently ignoring it.
    int fp8_format_set;
    int flash_attn;
    size_t cuda_scratch_mb;
    size_t scratch_mb;
    size_t model_mb;
    float peak_tflops;
    float peak_bandwidth;
    char doc_boundaries[16];     // off|mask|sentinel
    const char *corpus_manifest; // manifest with per-document offsets
    char manifest_split[32];     // manifest index to use (default "train")

    // Distributed data-parallel training. world_size and rank default to -1 to
    // mark "flag absent"; parse_args then reads WORLD_SIZE/RANK and finally
    // falls back to 1/0, so an explicit flag always wins over the environment.
    // dist_init_file is the file-based rendezvous path and is required when
    // world_size > 1. local_device is passed to cudaSetDevice before NCCL init
    // (-1 leaves CUDA_VISIBLE_DEVICES-driven selection alone).
    int world_size;
    int rank;
    const char *dist_init_file;
    double dist_timeout;
    int local_device;
    const char *dump_grads;
    int allow_world_change;
} args_t;

// Parse command-line arguments into args_t with default values.
// Calls exit(1) on error (same as original usage() behavior).
args_t parse_args(int argc, char **argv);

#ifdef __cplusplus
}
#endif
#endif // BLT_TRAIN_ARGS_H
