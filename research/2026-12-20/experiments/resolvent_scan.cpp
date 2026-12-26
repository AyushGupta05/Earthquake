// P188. Integrate each column of bounded test factors on a positive grid.
// A prefix and suffix omit the requested input even in floating point.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using Index = std::int64_t;

struct Scale {
    double value = 1.;
    Index shift = 0;

    void multiply(double factor) {
        value *= factor;  // each factor lies between 1/32 and 32
        if (value > 0x1p160) {
            value *= 0x1p-320;
            ++shift;
        } else if (value < 0x1p-160) {
            value *= 0x1p320;
            --shift;
        }
    }
};

inline double component(double mass, const Scale& a, const Scale& b, double cap) {
    const Index power = a.shift + b.shift;
    // Before the exponent adjustment, a.value * b.value lies in [2^-320, 2^320].
    // We require mass >= 2^-128 and cap <= 2^128.
    if (power >= 2) return cap;
    if (power <= -5) return 0.;  // smaller than the least double subnormal
    const double x = (a.value*b.value)*mass;
    return power == 0 ? x : std::ldexp(x, static_cast<int>(320*power));
}
}

extern "C" int resolvent_scan(
    Index n, Index columns, Index m, double cap, const double* factors,
    const double* u, const double* complement, const double* mass, double* answer
) {
    if (n < 1 || columns < 1 || m < 1 || !(cap > 0. && cap <= 0x1p128)) return 1;
    for (Index j=0; j<m; ++j) {
        if (!(u[j] >= 0. && u[j] <= 1. && complement[j] >= 0. &&
              complement[j] <= 1. && mass[j] >= 0x1p-128 && mass[j] <= 1. &&
              std::abs(u[j]+complement[j]-1.) < 1.e-14)) return 2;
    }
    try {
        std::vector<Scale> prefix(n);
        std::vector<double> terms(n);
        for (Index c=0; c<columns; ++c) {
            const double* x = factors+c*n;
            double* out = answer+c*(n+1);
            for (Index i=0; i<n; ++i)
                if (!(x[i] >= .03125 && x[i] <= 32.)) return 3;
            std::fill(out, out+n+1, 0.);
            for (Index j=0; j<m; ++j) {
                Scale left, right;
                for (Index i=0; i<n; ++i) {
                    const double term = complement[j]+u[j]*x[i];
                    terms[i] = term;
                    prefix[i] = left;
                    left.multiply(term);
                }
                // The last output uses the whole panel, for a diagnostic only.
                out[n] = std::min(cap, out[n]+component(mass[j], left, right, cap));
                bool complete = out[n] == cap;
                for (Index i=n; i-- > 0;) {
                    out[i] = std::min(cap, out[i]+component(mass[j], prefix[i], right, cap));
                    complete = complete && out[i] == cap;
                    right.multiply(terms[i]);
                }
                // Every further contribution is nonnegative.
                if (complete) break;
            }
        }
    } catch (...) {
        return 4;
    }
    return 0;
}
