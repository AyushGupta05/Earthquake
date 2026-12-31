// Exact enumeration for the odd-size four-block example. C++17, no fast math.
// All buffers belong to the caller. Each row has four arrays of length 2*m
// (the second half is a copy), so shifted inner loops are contiguous.
#include <algorithm>
#include <cstdint>
#include <limits>

using I = std::int32_t;

extern "C" void global_sum(I n, I m, const double *rows, double *out) {
    for (I j = 0; j < n; ++j) {
        const double *x = rows + j * (8 * m);
        double z = 0;
        for (I v = 0; v < m; ++v) {
            const double *c = x + 4 * m + v;
            const double *d = x + 6 * m + (2 * v) % m;
            // Independent partial sums allow vectorization without reordering
            // any one reduction or enabling approximate arithmetic.
            double h[8] = {};
            I u = 0;
            for (; u <= m - 8; u += 8)
                for (I k = 0; k < 8; ++k)
                    h[k] += x[u + k] * c[u + k] * d[u + k];
            double r = 0;
            for (double a : h) r += a;
            for (; u < m; ++u) r += x[u] * c[u] * d[u];
            z += x[2 * m + v] * r;
        }
        out[j] = z;
    }
}

static inline I least(I a, I b, I c, I d) {
    return std::min(std::min(a, b), std::min(c, d));
}

// The index v*m+u breaks ties in observed order. A winning triple omits
// the first block with the least score, recorded in the fifth column.
extern "C" void global_max(I n, I m, const I *rows, I *out) {
    constexpr I lo = std::numeric_limits<I>::lowest();
    for (I j = 0; j < n; ++j) {
        const I *x = rows + j * (8 * m);
        I *y = out + 5 * j;
        y[0] = y[1] = lo;
        for (I v = 0; v < m; ++v) {
            const I b = x[2 * m + v];
            const I *c = x + 4 * m + v;
            const I *d = x + 6 * m + (2 * v) % m;
            I best3 = lo, best4 = lo;
            for (I u = 0; u < m; ++u) {
                I s = x[u] + b + c[u] + d[u];
                best3 = std::max(best3, s - least(x[u], b, c[u], d[u]));
                best4 = std::max(best4, s);
            }
            if (best3 <= y[0] && best4 <= y[1]) continue;
            for (I u = 0; u < m; ++u) {
                I l = least(x[u], b, c[u], d[u]);
                I s = x[u] + b + c[u] + d[u];
                if (s - l == best3 && best3 > y[0]) {
                    y[0] = best3;
                    y[2] = v * m + u;
                    y[4] = x[u] == l ? 0 : (b == l ? 1 : (c[u] == l ? 2 : 3));
                }
                if (s == best4 && best4 > y[1]) {
                    y[1] = best4;
                    y[3] = v * m + u;
                }
                if (best3 <= y[0] && best4 <= y[1]) break;
            }
        }
    }
}
