/* Independent C-side checked ABI regression harness for ASan/UBSan. */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sched.h>

typedef struct Model Model;
typedef struct VFoldGuardedCache VFoldGuardedCache;

Model *vf_load_checked(const char *path);
int vf_model_free(Model *m);
VFoldGuardedCache *vf_cache_new_checked(Model *m, int capacity);
int vf_cache_reset_checked(Model *m, VFoldGuardedCache *cache);
int vf_cache_free_checked(Model *m, VFoldGuardedCache *cache);
int vf_step_checked(Model *m, VFoldGuardedCache *cache, int token, float *logits, size_t logits_count);
int vf_set_threads_checked(int threads);

static void require(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "VFOLD_ASAN_HARNESS_FAIL: %s\n", what);
        exit(2);
    }
}

static int corrupt_header(const char *source, char *out_path, size_t cap) {
    char pattern[] = "/tmp/vfold-corrupt-XXXXXX";
    int in = open(source, O_RDONLY);
    if (in < 0) return -1;
    int out = mkstemp(pattern);
    if (out < 0) { close(in); return -1; }
    int hdr[7];
    size_t got = 0;
    while (got < sizeof(hdr)) {
        ssize_t n = read(in, ((char *)hdr) + got, sizeof(hdr) - got);
        if (n <= 0) { close(in); close(out); unlink(pattern); return -1; }
        got += (size_t)n;
    }
    hdr[0] = 0; /* Invalid vocabulary: preflight must reject before allocation/load. */
    if (write(out, hdr, sizeof(hdr)) != (ssize_t)sizeof(hdr)) {
        close(in); close(out); unlink(pattern); return -1;
    }
    char buf[1 << 16];
    for (;;) {
        ssize_t n = read(in, buf, sizeof(buf));
        if (n < 0) { close(in); close(out); unlink(pattern); return -1; }
        if (n == 0) break;
        size_t off = 0;
        while (off < (size_t)n) {
            ssize_t w = write(out, buf + off, (size_t)n - off);
            if (w <= 0) { close(in); close(out); unlink(pattern); return -1; }
            off += (size_t)w;
        }
    }
    close(in);
    if (fsync(out) != 0) { close(out); unlink(pattern); return -1; }
    close(out);
    if (strlen(pattern) + 1 > cap) { unlink(pattern); return -1; }
    strcpy(out_path, pattern);
    return 0;
}

int main(int argc, char **argv) {
    require(argc == 2, "usage: harness MODEL_BIN");
    FILE *f = fopen(argv[1], "rb");
    require(f != NULL, "open synthetic model");
    int hdr[7];
    require(fread(hdr, sizeof(int), 7, f) == 7, "read model header");
    fclose(f);
    const int vocab = hdr[0];
    require(vocab > 1 && vocab <= 1000000, "vocabulary bounds");

    char corrupt[128] = {0};
    require(corrupt_header(argv[1], corrupt, sizeof(corrupt)) == 0, "create corrupt file");
    require(vf_load_checked(corrupt) == NULL, "reject malformed header");
    unlink(corrupt);

    Model *model = vf_load_checked(argv[1]);
    require(model != NULL, "checked load");
    VFoldGuardedCache *cache = vf_cache_new_checked(model, 8);
    require(cache != NULL, "checked cache allocation");
    require(vf_cache_new_checked(model, 0) == NULL, "reject zero cache capacity");
    require(vf_set_threads_checked(1) == 0, "admit one CPU thread");
    require(vf_set_threads_checked(0) == -1, "reject zero threads");

    float *logits = (float *)calloc((size_t)vocab, sizeof(float));
    require(logits != NULL, "allocate logits");
    for (int i = 0; i < 8; i++) {
        require(vf_step_checked(model, cache, i, logits, (size_t)vocab) == 0, "valid token step");
        for (int j = 0; j < vocab; j++) require(isfinite(logits[j]), "finite output logits");
    }
    require(vf_step_checked(model, cache, 0, logits, (size_t)vocab) == -4, "enforce cache capacity");
    require(vf_step_checked(model, cache, vocab, logits, (size_t)vocab) == -3, "reject out of range token");
    require(vf_step_checked(model, cache, 0, logits, (size_t)vocab - 1) == -3, "reject short output buffer");
    require(vf_step_checked((Model *)(uintptr_t)1, cache, 0, logits, (size_t)vocab) == -2, "reject wrong model owner");
    require(vf_model_free(model) == -2, "refuse model destruction with live cache");
    require(vf_cache_reset_checked(model, cache) == 0, "reset live cache");
    require(vf_cache_free_checked(model, cache) == 0, "free live cache");
    require(vf_cache_reset_checked(model, cache) == -2, "reject stale cache reset");
    require(vf_cache_free_checked(model, cache) == -2, "reject stale cache free");
    require(vf_model_free(model) == 0, "destroy model after cache free");
    free(logits);
    puts("VFOLD_ASAN_UBSAN_PASS");
    return 0;
}
