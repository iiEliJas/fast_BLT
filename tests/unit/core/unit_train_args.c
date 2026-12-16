#include <stddef.h>
#include <string.h>

#include "test_helpers.h"
#include "train_args.h"

// args_t is returned by value, so gcc may build it in a temporary and copy it
// out. A --save-dir template stored as a pointer into that temporary reads back
// empty once the stack is reused, which is how the Kaggle Release run died on
// rename("") at its first periodic save. Scrub the stack between parse and use
// so a regression shows up here instead of a thousand steps into a session.
__attribute__((noinline)) static void scrub_stack(void) {
    volatile unsigned char buf[65536];
    for (size_t i = 0; i < sizeof(buf); ++i) buf[i] = 0;
}

int run_train_args_lifetime_tests(void) {
    char *argv[] = {"train_blt_d",
                    "--corpus",
                    "x",
                    "--save-dir",
                    "/kaggle/working/run",
                    "--save-best",
                    "/kaggle/working/run/checkpoints/best.fblt",
                    "--save-best-optim",
                    "/kaggle/working/run/checkpoints/best.fbop",
                    "--eval-corpus",
                    "heldout.bin",
                    "--eval-every",
                    "5000",
                    NULL};

    args_t a = parse_args(13, argv);
    scrub_stack();

    TEST_ASSERT(a.save_path != NULL);
    TEST_ASSERT(strcmp(a.save_path, "/kaggle/working/run/checkpoints/step_%06d.fblt") == 0);
    TEST_ASSERT(a.save_optim_path != NULL);
    TEST_ASSERT(strcmp(a.save_optim_path, "/kaggle/working/run/checkpoints/step_%06d.fbop") == 0);
    TEST_ASSERT(a.save_best_path != NULL);
    TEST_ASSERT(strcmp(a.save_best_path, "/kaggle/working/run/checkpoints/best.fblt") == 0);

    // Distributed flags: explicit values must survive parsing unchanged. This
    // exercises the sentinel -> value path without a real rendezvous.
    char *dargv[] = {"train_blt_d", "--corpus",       "x", "--backend",        "cuda",         "--world-size",
                     "2",           "--rank",         "1", "--dist-init-file", "/tmp/nccl.id", "--dist-timeout",
                     "12.5",        "--local-device", "0", "--dump-grads",     "/tmp/g.bin",   "--allow-world-change",
                     NULL};
    args_t d = parse_args(18, dargv);
    scrub_stack();

    TEST_ASSERT(d.world_size == 2);
    TEST_ASSERT(d.rank == 1);
    TEST_ASSERT(d.dist_init_file != NULL && strcmp(d.dist_init_file, "/tmp/nccl.id") == 0);
    TEST_ASSERT(d.dist_timeout == 12.5);
    TEST_ASSERT(d.local_device == 0);
    TEST_ASSERT(d.dump_grads != NULL && strcmp(d.dump_grads, "/tmp/g.bin") == 0);
    TEST_ASSERT(d.allow_world_change == 1);

    return 1;
}
