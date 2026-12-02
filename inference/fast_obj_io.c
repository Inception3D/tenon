// Fast, exact I/O for plain triangle OBJ files.
//
// Reader: accepts ONLY '#' comment lines, blank lines, "v x y z" and "f a b c" (1-based, no
// slashes, all v before any f). Anything else -> status < 0 and the Python side falls back to
// trimesh. Floats go through strtod (correctly rounded, same as Python float()).
//
// Writer: reproduces trimesh.exchange.obj.export_obj byte for byte for a bare Trimesh:
//   "# https://github.com/mikedh/trimesh\n" + "v %.8f %.8f %.8f\n"* + "f %d %d %d\n"* + "\n"
// glibc printf("%.8f") and Python "{:.8f}" are both correctly rounded (ties-to-even on the exact
// binary value), so the digits agree.
//
// Both run in parallel chunks with OpenMP; numeric work uses the "C" locale explicitly.

#define _GNU_SOURCE
#include <locale.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static locale_t c_locale(void) {
    static locale_t loc = (locale_t)0;
    if (!loc) loc = newlocale(LC_ALL_MASK, "C", (locale_t)0);
    return loc;
}

// Chunk c covers [start, end) of buf, both on line starts.
static void chunk_bounds(const char* buf, int64_t len, int64_t nchunks, int64_t c,
                         int64_t* s, int64_t* e) {
    int64_t a = len * c / nchunks, b = len * (c + 1) / nchunks;
    if (c > 0 && a > 0) {
        const char* p = memchr(buf + a - 1, '\n', len - (a - 1));
        a = p ? (p - buf) + 1 : len;
    }
    if (c < nchunks - 1 && b > 0) {
        const char* p = memchr(buf + b - 1, '\n', len - (b - 1));
        b = p ? (p - buf) + 1 : len;
    } else {
        b = len;
    }
    if (b < a) b = a;
    *s = a;
    *e = b;
}

static int is_space(char ch) { return ch == ' ' || ch == '\t' || ch == '\r'; }

// Classify line at p (len n, no '\n'): 1 = v, 2 = f, 0 = skip, -1 = unsupported.
static int classify(const char* p, int64_t n) {
    int64_t i = 0;
    while (i < n && is_space(p[i])) ++i;
    if (i == n || p[i] == '#') return 0;
    if (n - i >= 2 && p[i] == 'v' && p[i + 1] == ' ') return 1;
    if (n - i >= 2 && p[i] == 'f' && p[i + 1] == ' ') return 2;
    return -1;
}

// Pass 1: per-chunk counts of v and f lines. Returns 0, or -1 for an unsupported line, or -2
// if a v line appears after an f line (within or across chunks).
int obj_count(const char* buf, int64_t len, int64_t nchunks, int64_t* cv, int64_t* cf,
              int nthreads) {
    int status = 0;
    int64_t* first_f = calloc(nchunks, sizeof(int64_t));  // chunk has an f before a v?
    int64_t* last_v = calloc(nchunks, sizeof(int64_t));
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int64_t c = 0; c < nchunks; ++c) {
        int64_t s, e, nv = 0, nf = 0;
        int seen_f = 0, bad = 0;
        chunk_bounds(buf, len, nchunks, c, &s, &e);
        for (int64_t p = s; p < e;) {
            const char* nl = memchr(buf + p, '\n', e - p);
            int64_t q = nl ? (nl - buf) : e;
            int k = classify(buf + p, q - p);
            if (k < 0) bad = -1;
            else if (k == 1) { ++nv; if (seen_f && !bad) bad = -2; }
            else if (k == 2) { ++nf; seen_f = 1; }
            p = q + 1;
        }
        cv[c] = nv;
        cf[c] = nf;
        first_f[c] = seen_f;
        last_v[c] = nv;
        if (bad) {
#pragma omp critical
            if (status == 0 || bad == -1) status = bad;
        }
    }
    if (status == 0) {  // across chunks: once any chunk had an f, no later chunk may have a v
        int seen = 0;
        for (int64_t c = 0; c < nchunks; ++c) {
            if (seen && last_v[c]) { status = -2; break; }
            if (first_f[c]) seen = 1;
        }
    }
    free(first_f);
    free(last_v);
    return status;
}

// Parse one number token starting at *pp; only [0-9+-.eE] allowed. Returns 0 on success.
static int parse_double(const char** pp, const char* end, double* out) {
    const char* p = *pp;
    while (p < end && is_space(*p)) ++p;
    const char* t = p;
    while (t < end && ((*t >= '0' && *t <= '9') || *t == '-' || *t == '+' || *t == '.' ||
                       *t == 'e' || *t == 'E')) ++t;
    if (t == p || (t < end && !is_space(*t))) return -1;
    char tmp[64];
    int64_t n = t - p;
    if (n >= (int64_t)sizeof(tmp)) return -1;
    memcpy(tmp, p, n);
    tmp[n] = 0;
    char* stop;
    *out = strtod_l(tmp, &stop, c_locale());
    if (stop != tmp + n) return -1;
    *pp = t;
    return 0;
}

static int parse_index(const char** pp, const char* end, int64_t* out) {
    const char* p = *pp;
    while (p < end && is_space(*p)) ++p;
    const char* t = p;
    int64_t v = 0;
    while (t < end && *t >= '0' && *t <= '9') { v = v * 10 + (*t - '0'); ++t; }
    if (t == p || t - p > 18 || (t < end && !is_space(*t)) || v < 1) return -1;
    *out = v - 1;
    *pp = t;
    return 0;
}

static int rest_blank(const char* p, const char* end) {
    while (p < end && is_space(*p)) ++p;
    return p == end;
}

// Pass 2: fill V [nv,3] float64 and F [nf,3] int64 (0-based) using pass-1 offsets.
int obj_parse(const char* buf, int64_t len, int64_t nchunks, const int64_t* ov, const int64_t* of,
              double* V, int64_t* F, int nthreads) {
    int status = 0;
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int64_t c = 0; c < nchunks; ++c) {
        int64_t s, e, iv = ov[c], jf = of[c];
        int bad = 0;
        chunk_bounds(buf, len, nchunks, c, &s, &e);
        for (int64_t p = s; p < e && !bad;) {
            const char* nl = memchr(buf + p, '\n', e - p);
            int64_t q = nl ? (nl - buf) : e;
            const char* line = buf + p;
            const char* end = buf + q;
            int k = classify(line, q - p);
            if (k > 0) {
                const char* r = line;
                while (is_space(*r)) ++r;
                r += 1;  // skip 'v' / 'f'
                if (k == 1) {
                    for (int a = 0; a < 3 && !bad; ++a)
                        if (parse_double(&r, end, &V[3 * iv + a])) bad = 1;
                    ++iv;
                } else {
                    for (int a = 0; a < 3 && !bad; ++a)
                        if (parse_index(&r, end, &F[3 * jf + a])) bad = 1;
                    ++jf;
                }
                if (!bad && !rest_blank(r, end)) bad = 1;  // extra columns (colours, quads)
            }
            p = q + 1;
        }
        if (bad) {
#pragma omp critical
            status = -3;
        }
    }
    return status;
}

// ---- writer -------------------------------------------------------------------------------

static char* fmt_index(char* o, int64_t v) {
    char tmp[24];
    int n = 0;
    do { tmp[n++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (n) *o++ = tmp[--n];
    return o;
}

// Writes the trimesh-format OBJ to `path`. Returns 0 on success.
int obj_write(const char* path, const double* V, int64_t nv, const int64_t* F, int64_t nf,
              int64_t nchunks, int nthreads) {
    const int64_t total = nv + nf;
    char** bufs = calloc(nchunks, sizeof(char*));
    int64_t* sizes = calloc(nchunks, sizeof(int64_t));
    int status = 0;
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int64_t c = 0; c < nchunks; ++c) {
        locale_t old = uselocale(c_locale());
        const int64_t a = total * c / nchunks, b = total * (c + 1) / nchunks;
        int64_t cap = (b - a) * 48 + 64, used = 0;
        char* o = malloc(cap);
        for (int64_t r = a; r < b && o; ++r) {
            if (cap - used < 1024) {
                cap *= 2;
                o = realloc(o, cap);
                if (!o) break;
            }
            if (r < nv) {
                int w = snprintf(o + used, cap - used, "v %.8f %.8f %.8f\n", V[3 * r],
                                 V[3 * r + 1], V[3 * r + 2]);
                if (w < 0 || w >= cap - used) { free(o); o = NULL; break; }
                used += w;
            } else {
                const int64_t* f = F + 3 * (r - nv);
                char* p = o + used;
                *p++ = 'f';
                *p++ = ' ';
                p = fmt_index(p, f[0] + 1);
                *p++ = ' ';
                p = fmt_index(p, f[1] + 1);
                *p++ = ' ';
                p = fmt_index(p, f[2] + 1);
                *p++ = '\n';
                used = p - o;
            }
        }
        uselocale(old);
        bufs[c] = o;
        sizes[c] = used;
        if (!o) {
#pragma omp critical
            status = -1;
        }
    }
    FILE* fp = status ? NULL : fopen(path, "wb");
    if (!fp) status = status ? status : -2;
    if (fp) {
        static const char header[] = "# https://github.com/mikedh/trimesh\n";
        if (fwrite(header, 1, sizeof(header) - 1, fp) != sizeof(header) - 1) status = -3;
        for (int64_t c = 0; c < nchunks && !status; ++c)
            if (sizes[c] && fwrite(bufs[c], 1, sizes[c], fp) != (size_t)sizes[c]) status = -3;
        if (!status && fputc('\n', fp) == EOF) status = -3;
        if (fclose(fp) != 0 && !status) status = -3;
    }
    for (int64_t c = 0; c < nchunks; ++c) free(bufs[c]);
    free(bufs);
    free(sizes);
    return status;
}
