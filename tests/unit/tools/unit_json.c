#include <locale.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "test_helpers.h"
#include "test_suite.h"

#include "core/allocator.h"
#include "core/json.h"

int run_json_parser_tests(void) {
    blt_arena *arena = blt_arena_create(64 * 1024, BLT_BACKEND_CPU);
    TEST_ASSERT(arena != NULL);

    const char *doc = "{"
                      "\"name\":\"baseline_p4\","
                      "\"tag\":\"baseline_p4\","
                      "\"steps\":1000,"
                      "\"lr\":0.01,"
                      "\"ratio\":2.5e-1,"
                      "\"enabled\":true,"
                      "\"disabled\":false,"
                      "\"nothing\":null,"
                      "\"sizes\":[3,4,5],"
                      "\"model\":{\"embed_dim\":128,\"path\":\"a\\\\b\\n\"}"
                      "}";

    blt_json_value *root = blt_json_parse(arena, doc);
    TEST_ASSERT(root != NULL && root->type == BLT_JSON_OBJECT);

    TEST_ASSERT(strcmp(blt_json_get_string(root, "name", "x"), "baseline_p4") == 0);
    TEST_ASSERT(strcmp(blt_json_get_string(root, "tag", "x"), "baseline_p4") == 0);
    TEST_ASSERT(blt_json_get_int(root, "steps", -1) == 1000);
    TEST_ASSERT(blt_json_get_int(root, "missing", 7) == 7);
    TEST_ASSERT(fabs(blt_json_get_float(root, "lr", 0.0) - 0.01) < 1e-9);
    TEST_ASSERT(fabs(blt_json_get_float(root, "ratio", 0.0) - 0.25) < 1e-9);
    // int field readable as float
    TEST_ASSERT(fabs(blt_json_get_float(root, "steps", 0.0) - 1000.0) < 1e-9);
    TEST_ASSERT(blt_json_get_bool(root, "enabled", false) == true);
    TEST_ASSERT(blt_json_get_bool(root, "disabled", true) == false);
    TEST_ASSERT(blt_json_get_bool(root, "nothing", true) == true); // null -> fallback

    const blt_json_value *sizes = blt_json_get(root, "sizes");
    TEST_ASSERT(sizes != NULL && sizes->type == BLT_JSON_ARRAY);
    TEST_ASSERT(blt_json_array_size(sizes) == 3);
    TEST_ASSERT(blt_json_array_at(sizes, 0)->type == BLT_JSON_INT);
    TEST_ASSERT(blt_json_as_int(blt_json_array_at(sizes, 2)) == 5);
    TEST_ASSERT(blt_json_array_at(sizes, 3) == NULL);
    TEST_ASSERT(blt_json_array_size(root) == 0); // not an array

    const blt_json_value *model = blt_json_get(root, "model");
    TEST_ASSERT(model != NULL && model->type == BLT_JSON_OBJECT);
    TEST_ASSERT(blt_json_get_int(model, "embed_dim", 0) == 128);

    // escape decoding
    const blt_json_value *path_v = blt_json_get(model, "path");
    TEST_ASSERT(path_v != NULL && path_v->type == BLT_JSON_STRING);
    TEST_ASSERT(path_v->str_len == 4);
    TEST_ASSERT(memcmp(path_v->str_val, "a\\b\n", 4) == 0);

    // unicode escape
    blt_json_value *u = blt_json_parse(arena, "\"\\u0041\\u00e9\"");
    TEST_ASSERT(u != NULL && u->type == BLT_JSON_STRING);
    TEST_ASSERT(u->str_len == 3); // 'A' + 2-byte UTF-8 e-acute
    TEST_ASSERT((unsigned char)u->str_val[0] == 'A');
    TEST_ASSERT((unsigned char)u->str_val[1] == 0xC3);
    TEST_ASSERT((unsigned char)u->str_val[2] == 0xA9);

    // arrays at top level + nested empty containers
    blt_json_value *arr = blt_json_parse(arena, "[1,-2,3.5,\"s\",true,null,[],{}]");
    TEST_ASSERT(arr != NULL && arr->type == BLT_JSON_ARRAY);
    TEST_ASSERT(blt_json_array_size(arr) == 8);
    TEST_ASSERT(blt_json_as_int(blt_json_array_at(arr, 1)) == -2);
    TEST_ASSERT(fabs(blt_json_as_float(blt_json_array_at(arr, 2)) - 3.5) < 1e-9);
    TEST_ASSERT(strcmp(blt_json_as_string(blt_json_array_at(arr, 3)), "s") == 0);
    TEST_ASSERT(blt_json_as_bool(blt_json_array_at(arr, 4)) == true);
    TEST_ASSERT(blt_json_array_at(arr, 5)->type == BLT_JSON_NULL);
    TEST_ASSERT(blt_json_array_size(blt_json_array_at(arr, 6)) == 0);
    TEST_ASSERT(blt_json_array_size(blt_json_array_at(arr, 7)) == 0);

    // float-formatted int ("1e3" -> FLOAT 1000)
    blt_json_value *sci = blt_json_parse(arena, "{\"v\":1e3}");
    TEST_ASSERT(sci != NULL);
    TEST_ASSERT(blt_json_get(sci, "v")->type == BLT_JSON_FLOAT);
    TEST_ASSERT(blt_json_get_int(sci, "v", 0) == 1000);

    // Exactly BLT_JSON_MAX_DEPTH nested arrays parses successfully.
    {
        size_t depth = BLT_JSON_MAX_DEPTH;
        char *deep = (char *)malloc(2 * depth + 2);
        TEST_ASSERT(deep != NULL);
        size_t i = 0;
        for (size_t j = 0; j < depth; j++) deep[i++] = '[';
        deep[i++] = '0';
        for (size_t j = 0; j < depth; j++) deep[i++] = ']';
        deep[i] = '\0';

        blt_arena *deep_arena = blt_arena_create(256 * 1024, BLT_BACKEND_CPU);
        TEST_ASSERT(deep_arena != NULL);
        blt_json_value *deep_root = blt_json_parse(deep_arena, deep);
        const blt_json_value *cur = deep_root;
        for (size_t j = 0; j < depth; j++) {
            TEST_ASSERT(cur != NULL && cur->type == BLT_JSON_ARRAY);
            TEST_ASSERT(cur->num_children == 1);
            cur = cur->children[0];
        }
        TEST_ASSERT(cur != NULL && cur->type == BLT_JSON_INT);
        TEST_ASSERT(cur->int_val == 0);
        blt_arena_destroy(deep_arena);
        free(deep);
    }

#if !defined(_WIN32)
    // One level past the cap is fatal.
    {
        size_t depth = BLT_JSON_MAX_DEPTH + 1;
        pid_t pid = fork();
        TEST_ASSERT(pid >= 0);
        if (pid == 0) {
            (void)freopen("/dev/null", "w", stderr);
            blt_arena *child_arena = blt_arena_create(256 * 1024, BLT_BACKEND_CPU);
            char *deep = (char *)malloc(2 * depth + 2);
            if (!deep || !child_arena) _exit(2);
            size_t i = 0;
            for (size_t j = 0; j < depth; j++) deep[i++] = '[';
            deep[i++] = '0';
            for (size_t j = 0; j < depth; j++) deep[i++] = ']';
            deep[i] = '\0';
            blt_json_parse(child_arena, deep);
            _exit(0);
        }
        int status = 0;
        TEST_ASSERT(waitpid(pid, &status, 0) == pid);
        TEST_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) != 0);
    }
#endif

    // Numbers parse the same under a comma-decimal LC_NUMERIC locale.
    {
        char saved_locale[128];
        const char *current = setlocale(LC_NUMERIC, NULL);
        snprintf(saved_locale, sizeof(saved_locale), "%s", current ? current : "C");

        static const char *comma_locales[] = {
            "de_DE.UTF-8", "de_DE.utf8", "fr_FR.UTF-8", "fr_FR.utf8", "de_DE", "fr_FR", "es_ES.UTF-8", "it_IT.UTF-8",
        };
        int have_comma = 0;
        for (size_t i = 0; i < sizeof(comma_locales) / sizeof(comma_locales[0]); i++) {
            if (setlocale(LC_NUMERIC, comma_locales[i]) != NULL) {
                have_comma = 1;
                break;
            }
        }

        if (have_comma) {
            blt_arena *loc_arena = blt_arena_create(64 * 1024, BLT_BACKEND_CPU);
            TEST_ASSERT(loc_arena != NULL);
            blt_json_value *loc_root = blt_json_parse(loc_arena, "{\"a\":1.5,\"b\":-2.25e-1,\"c\":1e3}");
            double a = blt_json_get_float(loc_root, "a", 0.0);
            double b = blt_json_get_float(loc_root, "b", 0.0);
            double c = blt_json_get_float(loc_root, "c", 0.0);
            (void)setlocale(LC_NUMERIC, saved_locale);
            TEST_ASSERT(fabs(a - 1.5) < 1e-12);
            TEST_ASSERT(fabs(b - (-0.225)) < 1e-12);
            TEST_ASSERT(fabs(c - 1000.0) < 1e-9);
            blt_arena_destroy(loc_arena);
        } else {
            printf("  [info] no comma-decimal locale installed; locale regression check skipped\n");
            (void)setlocale(LC_NUMERIC, saved_locale);
        }
    }

    blt_arena_destroy(arena);
    return 1;
}
