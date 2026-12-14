/*
 * Fast fixed-point %.6f ASCII matrix formatting for .Q and .P outputs.
 *
 * Entries in [0, 9.9999995) (which covers all standard [0, 1] Q and P matrices)
 * format to an exact 9 bytes ("D.DDDDDD " or "D.DDDDDD\n"), allowing OpenMP
 * threads to format disjoint row slices directly into a single contiguous chunk
 * buffer in one pass with zero per-row offset tables or memory compaction.
 *
 * Arbitrary IEEE-754 float64 values (negatives, -0.0, >= 10, |x| >= 1e9, NaN,
 * +-Inf) are handled via a parallel per-thread growable buffer fallback.
 * Bit-level inspection via memcpy makes finiteness and sign checks immune to
 * -ffast-math (-ffinite-math-only).
 */
#ifndef ADM_FAST_IO_H
#define ADM_FAST_IO_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Largest non-negative IEEE-754 binary64 bit pattern for which
 * rint(x * 1000000.0) <= 9999999 (i.e. strictly below 9.9999995).
 * Because non-negative IEEE-754 doubles are ordered monotonically as unsigned
 * 64-bit integers and negative / Inf / NaN values all have bits >= 0x7ff0...,
 * a single unsigned comparison (bits <= ADM_MAX_FAST9_BITS) simultaneously
 * ensures: finite, sign == +0, and 1-digit integer part 0..9 after rounding.
 */
#define ADM_MAX_FAST9_BITS 0x4023ffffef39085eULL

/* Maximum bytes needed for "%.6f" + delimiter on any IEEE-754 double (-DBL_MAX is 318B). */
#define ADM_MAX_ENTRY_BYTES 384u

static const char _ADM_DIG2[200] = {
    '0','0','0','1','0','2','0','3','0','4','0','5','0','6','0','7','0','8','0','9',
    '1','0','1','1','1','2','1','3','1','4','1','5','1','6','1','7','1','8','1','9',
    '2','0','2','1','2','2','2','3','2','4','2','5','2','6','2','7','2','8','2','9',
    '3','0','3','1','3','2','3','3','3','4','3','5','3','6','3','7','3','8','3','9',
    '4','0','4','1','4','2','4','3','4','4','4','5','4','6','4','7','4','8','4','9',
    '5','0','5','1','5','2','5','3','5','4','5','5','5','6','5','7','5','8','5','9',
    '6','0','6','1','6','2','6','3','6','4','6','5','6','6','6','7','6','8','6','9',
    '7','0','7','1','7','2','7','3','7','4','7','5','7','6','7','7','7','8','7','9',
    '8','0','8','1','8','2','8','3','8','4','8','5','8','6','8','7','8','8','8','9',
    '9','0','9','1','9','2','9','3','9','4','9','5','9','6','9','7','9','8','9','9'
};

typedef struct {
    char* data;
    size_t len;
    size_t cap;
} adm_io_buf_t;

static inline void adm_io_buf_free(adm_io_buf_t* b) {
    free(b->data);
    b->data = NULL;
    b->len = 0u;
    b->cap = 0u;
}

static inline int adm_io_buf_reserve(adm_io_buf_t* b, size_t extra) {
    if (extra > ((size_t)-1) - b->len) {
        return 0;
    }
    size_t need = b->len + extra;
    if (need <= b->cap) {
        return 1;
    }
    size_t new_cap = b->cap ? b->cap : 4096u;
    while (new_cap < need) {
        if (new_cap > ((size_t)-1) / 2u) {
            new_cap = need;
            break;
        }
        new_cap *= 2u;
    }
    char* p = (char*)realloc(b->data, new_cap);
    if (p == NULL) {
        return 0;
    }
    b->data = p;
    b->cap = new_cap;
    return 1;
}

static inline void _adm_fmt_fast9(uint32_t scaled, char delim, char* dst) {
    uint32_t ip = scaled / 1000000u;
    uint32_t frac = scaled - ip * 1000000u;
    uint32_t hi = frac / 10000u;
    uint32_t rem = frac - hi * 10000u;
    uint32_t mid = rem / 100u;
    uint32_t lo = rem - mid * 100u;
    dst[0] = (char)('0' + ip);
    dst[1] = '.';
    memcpy(dst + 2, _ADM_DIG2 + hi * 2u, 2);
    memcpy(dst + 4, _ADM_DIG2 + mid * 2u, 2);
    memcpy(dst + 6, _ADM_DIG2 + lo * 2u, 2);
    dst[8] = delim;
}

/*
 * Optimistic single-pass fixed-width formatter for rows [r0, r1) of a chunk.
 * Returns 1 if every entry in [r0, r1) fit the 9-byte [0, 9.9999995) fast path,
 * or 0 immediately if any entry requires variable-width formatting.
 */
static inline int adm_io_format_rows_fast9(const double* chunk_mat,
                                           size_t r0,
                                           size_t r1,
                                           size_t K,
                                           char* chunk_out) {
    size_t row_bytes = K * 9u;
    for (size_t r = r0; r < r1; ++r) {
        const double* row = chunk_mat + r * K;
        char* dst = chunk_out + r * row_bytes;
        for (size_t k = 0; k < K; ++k) {
            double x = row[k];
            uint64_t bits;
            memcpy(&bits, &x, sizeof(uint64_t));
            if (bits > ADM_MAX_FAST9_BITS) {
                return 0;
            }
            uint32_t scaled = (uint32_t)rint(x * 1000000.0);
            _adm_fmt_fast9(scaled, ' ', dst + k * 9u);
        }
        dst[row_bytes - 1u] = '\n';
    }
    return 1;
}

/*
 * General %.6f formatter handling arbitrary IEEE-754 double values + delimiter.
 * Caller must ensure dst has at least ADM_MAX_ENTRY_BYTES bytes available.
 */
static inline size_t _adm_fmt_any(double x, char delim, char* dst) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(uint64_t));

    if (bits <= ADM_MAX_FAST9_BITS) {
        uint32_t scaled = (uint32_t)rint(x * 1000000.0);
        _adm_fmt_fast9(scaled, delim, dst);
        return 9u;
    }

    if (((bits >> 52) & 0x7FFULL) == 0x7FFULL) {
        if ((bits & 0x000FFFFFFFFFFFFFULL) != 0ULL) {
            memcpy(dst, "nan", 3);
            dst[3] = delim;
            return 4u;
        }
        if (bits >> 63) {
            memcpy(dst, "-inf", 4);
            dst[4] = delim;
            return 5u;
        }
        memcpy(dst, "inf", 3);
        dst[3] = delim;
        return 4u;
    }

    int neg = (int)(bits >> 63);
    uint64_t abs_bits = bits & 0x7FFFFFFFFFFFFFFFULL;
    double ax;
    memcpy(&ax, &abs_bits, sizeof(double));

    if (ax < 1e9) {
        uint64_t scaled = (uint64_t)rint(ax * 1000000.0);
        uint64_t ip = scaled / 1000000ULL;
        uint32_t frac = (uint32_t)(scaled - ip * 1000000ULL);
        char* p = dst;
        if (neg) {
            *p++ = '-';
        }
        if (ip < 10ULL) {
            *p++ = (char)('0' + (uint32_t)ip);
        } else if (ip < 100ULL) {
            memcpy(p, _ADM_DIG2 + (uint32_t)ip * 2u, 2);
            p += 2;
        } else {
            char rev[24];
            int pos = 24;
            while (ip >= 100ULL) {
                uint64_t q = ip / 100ULL;
                uint32_t r2 = (uint32_t)(ip - q * 100ULL);
                ip = q;
                pos -= 2;
                memcpy(rev + pos, _ADM_DIG2 + r2 * 2u, 2);
            }
            if (ip < 10ULL) {
                pos -= 1;
                rev[pos] = (char)('0' + (uint32_t)ip);
            } else {
                pos -= 2;
                memcpy(rev + pos, _ADM_DIG2 + (uint32_t)ip * 2u, 2);
            }
            int ilen = 24 - pos;
            memcpy(p, rev + pos, (size_t)ilen);
            p += ilen;
        }
        uint32_t hi = frac / 10000u;
        uint32_t rem = frac - hi * 10000u;
        uint32_t mid = rem / 100u;
        uint32_t lo = rem - mid * 100u;
        p[0] = '.';
        memcpy(p + 1, _ADM_DIG2 + hi * 2u, 2);
        memcpy(p + 3, _ADM_DIG2 + mid * 2u, 2);
        memcpy(p + 5, _ADM_DIG2 + lo * 2u, 2);
        p[7] = delim;
        return (size_t)(p + 8 - dst);
    }

    int n = snprintf(dst, ADM_MAX_ENTRY_BYTES - 1u, "%.6f", x);
    if (n <= 0) {
        return 0u;
    }
    if ((size_t)n >= ADM_MAX_ENTRY_BYTES - 1u) {
        n = (int)(ADM_MAX_ENTRY_BYTES - 2u);
    }
    for (int i = 0; i < n; ++i) {
        if (dst[i] == ',') {
            dst[i] = '.';
        }
    }
    dst[n] = delim;
    return (size_t)n + 1u;
}

/*
 * Variable-width formatter for rows [r0, r1) into a thread-local growable buffer.
 * Returns 1 on success, 0 on allocation failure.
 */
static inline int adm_io_format_rows_var(const double* chunk_mat,
                                         size_t r0,
                                         size_t r1,
                                         size_t K,
                                         adm_io_buf_t* out) {
    out->len = 0u;
    if (r1 <= r0) {
        return 1;
    }
    size_t est = (r1 - r0) * K * 12u + ADM_MAX_ENTRY_BYTES;
    if (!adm_io_buf_reserve(out, est)) {
        return 0;
    }
    for (size_t r = r0; r < r1; ++r) {
        const double* row = chunk_mat + r * K;
        for (size_t k = 0; k < K; ++k) {
            if (out->len + ADM_MAX_ENTRY_BYTES > out->cap) {
                if (!adm_io_buf_reserve(out, ADM_MAX_ENTRY_BYTES)) {
                    return 0;
                }
            }
            char delim = (k + 1u < K) ? ' ' : '\n';
            size_t nb = _adm_fmt_any(row[k], delim, out->data + out->len);
            if (nb == 0u) {
                return 0;
            }
            out->len += nb;
        }
    }
    return 1;
}

#endif /* ADM_FAST_IO_H */
