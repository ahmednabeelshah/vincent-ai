/* Checked, single-process ABI wrapper around the submitted vfold kernel.
 * Compile with vfold.c reachable on the include path:
 * cc -O3 -march=native -fopenmp -pthread -shared -fPIC -I<prototype-dir> vfold_checked.c -o libvfold_checked.so -lm
 *
 * The checked ABI is baseline-ISA code and refuses load/step unless AVX-512F/BW
 * are present. The legacy compute kernel remains AVX-512-only; AVX2/scalar C kernels
 * are not yet implemented. The wrapper validates artifacts, serializes legacy
 * global scratch/hook state, checks ownership, bounds context, and exposes destructors.
 */
#define _GNU_SOURCE
#include "vfold.c"
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif

typedef struct VFoldGuardedCache {
    Cache *inner;
    Model *owner;
    int capacity;
    struct VFoldGuardedCache *next;
} VFoldGuardedCache;

typedef struct VFoldModelRecord {
    Model *model;
    size_t cache_count;
    struct VFoldModelRecord *next;
} VFoldModelRecord;

static pthread_mutex_t vf_guard_lock = PTHREAD_MUTEX_INITIALIZER;
static VFoldModelRecord *vf_models = NULL;
static VFoldGuardedCache *vf_caches = NULL;

static VFoldGuardedCache *vf_find_cache(VFoldGuardedCache *cache) {
    for (VFoldGuardedCache *c = vf_caches; c; c = c->next)
        if (c == cache) return c;
    return NULL;
}

static int vf_checked_mul(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return -1;
    *out = a * b;
    return 0;
}

static int vf_read_exact(FILE *f, void *p, size_t n) {
    return f && p && fread(p, 1, n, f) == n ? 0 : -1;
}

static int vf_skip_exact(FILE *f, size_t n) {
    unsigned char buf[65536];
    while (n) {
        size_t take = n < sizeof(buf) ? n : sizeof(buf);
        if (fread(buf, 1, take, f) != take) return -1;
        n -= take;
    }
    return 0;
}

static int vf_skip_f32(FILE *f, size_t count) {
    size_t bytes = 0;
    return vf_checked_mul(count, sizeof(float), &bytes) == 0 ? vf_skip_exact(f, bytes) : -1;
}

static int vf_validate_mat(FILE *f, int rows, int expected_dt) {
    int dt = -1;
    size_t elements = 0, bytes = 0, scale_bytes = 0;
    if (rows < 64 || rows > 16384 || (rows % 64) != 0) return -1;
    if (vf_read_exact(f, &dt, sizeof(dt)) != 0 || dt < 0 || dt > 2 ||
        (expected_dt >= 0 && dt != expected_dt)) return -1;
    if (vf_checked_mul((size_t)rows, D, &elements) != 0) return -1;
    const size_t es = dt == 0 ? 4u : dt == 1 ? 2u : 1u;
    if (vf_checked_mul(elements, es, &bytes) != 0) return -1;
    if (dt == 2 && vf_checked_mul((size_t)rows, sizeof(float), &scale_bytes) != 0) return -1;
    if (vf_skip_exact(f, bytes) != 0) return -1;
    if (scale_bytes && vf_skip_exact(f, scale_bytes) != 0) return -1;
    return 0;
}

/* This validates the complete legacy export structure before vf_load can allocate
 * or index any model tensor. The source is copied to a private file before parsing,
 * so vf_load reads exactly the bytes that were validated. */
static int vf_validate_binary(const char *path) {
    struct stat file_stat = {0};
    if (stat(path, &file_stat) != 0 || !S_ISREG(file_stat.st_mode) ||
        file_stat.st_size <= 0 || (uint64_t)file_stat.st_size > (UINT64_C(2) << 30)) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int hdr[7] = {0};
    int ok = -1;
    if (vf_read_exact(f, hdr, sizeof(hdr)) != 0) goto done;
    const int V = hdr[0], heads = hdr[1], hd = hdr[2], lat = hdr[3];
    const int nl = hdr[4], maxseq = hdr[5], dt = hdr[6];
    if (V < 2 || V > MAXV || heads < 1 || heads > 4 || hd != 32 ||
        heads * hd != D || lat < 1 || lat > 512 || nl < 1 || nl > MAXL ||
        maxseq < 1 || maxseq > 4096 || dt < 0 || dt > 2) goto done;

    if (vf_skip_f32(f, (size_t)V * D) != 0 ||
        vf_skip_f32(f, D) != 0 ||
        vf_skip_f32(f, (size_t)V * D) != 0 ||
        vf_skip_f32(f, (size_t)maxseq * hd / 2) != 0 ||
        vf_skip_f32(f, (size_t)maxseq * hd / 2) != 0) goto done;

    for (int li = 0; li < nl; li++) {
        if (vf_skip_f32(f, D) != 0 ||
            vf_skip_f32(f, (size_t)D * D) != 0 ||
            vf_skip_f32(f, (size_t)lat * D) != 0 ||
            vf_skip_f32(f, lat) != 0 ||
            vf_skip_f32(f, (size_t)D * lat) != 0 ||
            vf_skip_f32(f, (size_t)D * lat) != 0 ||
            vf_skip_f32(f, (size_t)D * D) != 0 ||
            vf_skip_f32(f, hd) != 0 ||
            vf_skip_f32(f, hd) != 0 ||
            vf_skip_f32(f, D) != 0) goto done;

        int np = 0, nb = 0;
        if (vf_read_exact(f, &np, sizeof(np)) != 0 ||
            vf_read_exact(f, &nb, sizeof(nb)) != 0 ||
            np < 1 || np > MAXP || nb < 1 || nb > MAXB) goto done;
        if (vf_skip_f32(f, (size_t)np * D) != 0) goto done;

        for (int bi = 0; bi < nb; bi++) {
            int kind = -1, peer = -1, mid = -1;
            float coef = 0.f, bscale = 0.f;
            if (vf_read_exact(f, &kind, sizeof(kind)) != 0 ||
                vf_read_exact(f, &peer, sizeof(peer)) != 0 ||
                vf_read_exact(f, &mid, sizeof(mid)) != 0 ||
                vf_read_exact(f, &coef, sizeof(coef)) != 0 ||
                vf_read_exact(f, &bscale, sizeof(bscale)) != 0) goto done;
            if (kind < 0 || kind > 4 || peer < 0 || peer >= np ||
                mid < 64 || mid > 16384 || (mid % 64) != 0 ||
                !isfinite(coef) || !isfinite(bscale)) goto done;
            if (vf_skip_f32(f, D) != 0) goto done; /* branch norm */
            if (kind == 0 || kind == 1) {
                if (vf_validate_mat(f, mid, dt) != 0 ||
                    vf_validate_mat(f, mid, dt) != 0 ||
                    vf_validate_mat(f, mid, dt) != 0) goto done;
            } else if (kind == 2) {
                if (vf_validate_mat(f, mid, dt) != 0 ||
                    vf_validate_mat(f, mid, dt) != 0) goto done;
            } else if (kind == 3) {
                if (mid != D || vf_validate_mat(f, D, dt) != 0) goto done;
            } else {
                if (vf_validate_mat(f, mid, dt) != 0 ||
                    vf_skip_f32(f, mid) != 0 || vf_validate_mat(f, mid, dt) != 0) goto done;
            }
        }
    }
    if (fgetc(f) != EOF || ferror(f)) goto done;
    ok = 0;
done:
    fclose(f);
    return ok;
}

static int vf_copy_to_private_temp(const char *source, char *temp_path, size_t temp_cap) {
    if (!source || !temp_path || temp_cap < 32) return -1;
    struct stat before = {0}, opened = {0}, after = {0};
    if (lstat(source, &before) != 0 || !S_ISREG(before.st_mode) || S_ISLNK(before.st_mode) ||
        before.st_size <= 0 || (uint64_t)before.st_size > (UINT64_C(2) << 30)) return -1;
    int in = open(source, O_RDONLY | O_NOFOLLOW);
    if (in < 0) return -1;
    if (fstat(in, &opened) != 0 || !S_ISREG(opened.st_mode) ||
        opened.st_dev != before.st_dev || opened.st_ino != before.st_ino) {
        close(in);
        return -1;
    }
    char pattern[] = "/tmp/vfold-checked-XXXXXX";
    int out = mkstemp(pattern);
    if (out < 0) { close(in); return -1; }
    size_t copied = 0;
    unsigned char buf[1 << 20];
    int result = 0;
    for (;;) {
        ssize_t n = read(in, buf, sizeof(buf));
        if (n < 0) { if (errno == EINTR) continue; result = -1; break; }
        if (n == 0) break;
        size_t off = 0;
        while (off < (size_t)n) {
            ssize_t w = write(out, buf + off, (size_t)n - off);
            if (w < 0) { if (errno == EINTR) continue; result = -1; break; }
            if (w == 0) { result = -1; break; }
            off += (size_t)w;
        }
        if (result != 0) break;
        copied += (size_t)n;
    }
    if (fstat(in, &after) != 0 || after.st_size != opened.st_size ||
        after.st_ino != opened.st_ino || copied != (size_t)opened.st_size ||
        after.st_mtim.tv_sec != opened.st_mtim.tv_sec ||
        after.st_mtim.tv_nsec != opened.st_mtim.tv_nsec ||
        after.st_ctim.tv_sec != opened.st_ctim.tv_sec ||
        after.st_ctim.tv_nsec != opened.st_ctim.tv_nsec) result = -1;
    if (fsync(out) != 0) result = -1;
    close(in);
    close(out);
    if (result != 0 || strlen(pattern) + 1 > temp_cap) {
        unlink(pattern);
        return -1;
    }
    memcpy(temp_path, pattern, strlen(pattern) + 1);
    return 0;
}

static void vf_free_mat_checked(Mat *mat) {
    if (!mat) return;
    free(mat->p);
    free(mat->scale);
    mat->p = NULL;
    mat->scale = NULL;
    mat->rows = 0;
}

static void vf_free_model_memory(Model *m) {
    if (!m) return;
    free(m->embed); free(m->fn); free(m->lm); free(m->cosv); free(m->sinv);
    int nl = m->nl;
    if (nl < 0) nl = 0;
    if (nl > MAXL) nl = MAXL;
    for (int li = 0; li < nl; li++) {
        Layer *L = &m->l[li];
        free(L->an); free(L->qp); free(L->kvd); free(L->kvn);
        free(L->kup); free(L->vup); free(L->op);
        free(L->qn); free(L->kn); free(L->mn); free(L->router);
        int nb = L->nb;
        if (nb < 0) nb = 0;
        if (nb > MAXB) nb = MAXB;
        for (int bi = 0; bi < nb; bi++) {
            Branch *b = &L->b[bi];
            free(b->nw); free(b->nvec);
            vf_free_mat_checked(&b->g);
            vf_free_mat_checked(&b->u);
            vf_free_mat_checked(&b->dn);
        }
    }
    free(m);
}

static VFoldModelRecord *vf_find_model(Model *m) {
    for (VFoldModelRecord *r = vf_models; r; r = r->next)
        if (r->model == m) return r;
    return NULL;
}

Model *vf_load_checked(const char *path) {
    char private_path[128] = {0};
    if (vf_copy_to_private_temp(path, private_path, sizeof(private_path)) != 0) return NULL;
    if (vf_validate_binary(private_path) != 0) {
        unlink(private_path);
        return NULL;
    }
    Model *m = vf_load(private_path);
    unlink(private_path);
    if (!m) return NULL;
    VFoldModelRecord *record = (VFoldModelRecord *)calloc(1, sizeof(*record));
    if (!record) { vf_free_model_memory(m); return NULL; }
    record->model = m;
    pthread_mutex_lock(&vf_guard_lock);
    record->next = vf_models;
    vf_models = record;
    pthread_mutex_unlock(&vf_guard_lock);
    return m;
}

int vf_model_free(Model *m) {
    if (!m) return -1;
    pthread_mutex_lock(&vf_guard_lock);
    VFoldModelRecord **link = &vf_models;
    while (*link && (*link)->model != m) link = &(*link)->next;
    if (!*link) { pthread_mutex_unlock(&vf_guard_lock); return -1; }
    VFoldModelRecord *record = *link;
    if (record->cache_count != 0) { pthread_mutex_unlock(&vf_guard_lock); return -2; }
    *link = record->next;
    pthread_mutex_unlock(&vf_guard_lock);
    free(record);
    vf_free_model_memory(m);
    return 0;
}

VFoldGuardedCache *vf_cache_new_checked(Model *m, int capacity) {
    if (!m || capacity < 1 || capacity > m->maxseq) return NULL;
    pthread_mutex_lock(&vf_guard_lock);
    VFoldModelRecord *record = vf_find_model(m);
    if (!record) { pthread_mutex_unlock(&vf_guard_lock); return NULL; }
    Cache *inner = (Cache *)calloc(1, sizeof(*inner));
    if (!inner) { pthread_mutex_unlock(&vf_guard_lock); return NULL; }
    size_t floats = 0, bytes = 0;
    if (vf_checked_mul((size_t)capacity, D, &floats) != 0 ||
        vf_checked_mul(floats, sizeof(float), &bytes) != 0) {
        free(inner);
        pthread_mutex_unlock(&vf_guard_lock);
        return NULL;
    }
    for (int li = 0; li < m->nl; li++) {
        if (posix_memalign((void **)&inner->k[li], 64, bytes) != 0 ||
            posix_memalign((void **)&inner->v[li], 64, bytes) != 0) {
            for (int j = 0; j <= li; j++) { free(inner->k[j]); free(inner->v[j]); }
            free(inner);
            pthread_mutex_unlock(&vf_guard_lock);
            return NULL;
        }
        memset(inner->k[li], 0, bytes);
        memset(inner->v[li], 0, bytes);
    }
    VFoldGuardedCache *guard = (VFoldGuardedCache *)calloc(1, sizeof(*guard));
    if (!guard) {
        for (int li = 0; li < m->nl; li++) { free(inner->k[li]); free(inner->v[li]); }
        free(inner);
        pthread_mutex_unlock(&vf_guard_lock);
        return NULL;
    }
    guard->inner = inner;
    guard->owner = m;
    guard->capacity = capacity;
    guard->next = vf_caches;
    vf_caches = guard;
    record->cache_count++;
    pthread_mutex_unlock(&vf_guard_lock);
    return guard;
}

int vf_cache_reset_checked(Model *m, VFoldGuardedCache *guard) {
    if (!m || !guard) return -1;
    pthread_mutex_lock(&vf_guard_lock);
    VFoldModelRecord *record = vf_find_model(m);
    VFoldGuardedCache *live = vf_find_cache(guard);
    if (!record || !live || live->owner != m || !live->inner) {
        pthread_mutex_unlock(&vf_guard_lock);
        return -2;
    }
    vf_cache_reset(live->inner);
    pthread_mutex_unlock(&vf_guard_lock);
    return 0;
}

int vf_cache_free_checked(Model *m, VFoldGuardedCache *guard) {
    if (!m || !guard) return -1;
    pthread_mutex_lock(&vf_guard_lock);
    VFoldModelRecord *record = vf_find_model(m);
    VFoldGuardedCache **link = &vf_caches;
    while (*link && *link != guard) link = &(*link)->next;
    if (!record || !*link || guard->owner != m || !guard->inner || record->cache_count == 0) {
        pthread_mutex_unlock(&vf_guard_lock);
        return -2;
    }
    VFoldGuardedCache *live = *link;
    *link = live->next;
    vf_cache_free(m, live->inner);
    live->inner = NULL;
    live->owner = NULL;
    record->cache_count--;
    pthread_mutex_unlock(&vf_guard_lock);
    free(live);
    return 0;
}

int vf_step_checked(Model *m, VFoldGuardedCache *guard, int token,
                     float *logits, size_t logits_count) {
    if (!m || !guard || !logits) return -1;
    pthread_mutex_lock(&vf_guard_lock);
    VFoldModelRecord *record = vf_find_model(m);
    VFoldGuardedCache *live = vf_find_cache(guard);
    if (!record || !live || live->owner != m || !live->inner) {
        pthread_mutex_unlock(&vf_guard_lock);
        return -2;
    }
    if (token < 0 || token >= m->V || logits_count < (size_t)m->V) {
        pthread_mutex_unlock(&vf_guard_lock);
        return -3;
    }
    if (live->inner->len < 0 || live->inner->len >= live->capacity ||
        live->capacity > m->maxseq) {
        pthread_mutex_unlock(&vf_guard_lock);
        return -4;
    }
    /* Serialize the legacy global scratch/hook state; this runtime is not reentrant. */
    vf_step(m, live->inner, token, logits);
    pthread_mutex_unlock(&vf_guard_lock);
    return 0;
}

int vf_set_threads_checked(int threads) {
    cpu_set_t allowed;
    int available = omp_get_num_procs();
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        int bound = CPU_COUNT(&allowed);
        if (bound > 0) available = bound;
    }
    if (threads < 1 || threads > available) return -1;
    pthread_mutex_lock(&vf_guard_lock);
    omp_set_dynamic(0);
    omp_set_nested(0);
    omp_set_max_active_levels(1);
    omp_set_num_threads(threads);
    pthread_mutex_unlock(&vf_guard_lock);
    return 0;
}
