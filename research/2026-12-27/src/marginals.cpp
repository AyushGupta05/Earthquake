// Exact Global anchor marginals. Rows have four contiguous length-2m buffers.
// Duplication permits contiguous sums before folding modulo m.
#include <cstdint>
using I = std::int32_t;

extern "C" void marginal_sums(I n, I m, const double *rows, double *out) {
    for (I j = 0; j < n; ++j) {
        const double *x = rows + j * (8 * m);
        double *w = out + j * (8 * m);
        for (I v = 0; v < m; ++v) {
            I k = 4 * m + v;
            I l = 6 * m + (2 * v) % m;
            double r[4] = {};
            for (I u = 0; u < m; ++u) {
                double z = x[u] * x[2*m + v] * x[k+u] * x[l+u];
                w[u] += z;
                r[u % 4] += z;
                w[k+u] += z;
                w[l+u] += z;
            }
            w[2*m + v] = (r[0] + r[1]) + (r[2] + r[3]);
        }
    }
}
