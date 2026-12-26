// P198. The effects of the observed label and the row's continuous
// histogram on seven midpoint scores. No dependence on the order of pairs.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
using I = std::int64_t;

struct Histogram {
    const double *p, *cdf, *area;
    I k;
    double lower, width, cutoff, ft, base;
    bool empty;

    double integral(double x) const {
        const double raw = (x-lower)/width;
        const double u = std::clamp(raw, 0., double(k));
        const I j = std::min<I>(static_cast<I>(u), k-1);
        const double h = u-j;
        return area[j]+(width*h)*(cdf[j]+(.5*h)*p[j])
               +std::max(x-(lower+width*k), 0.);
    }

    void loss(double x, double& all, double& high) const {
        const double d = x-cutoff;
        all = 2.*(integral(x)-base)-d;
        high = empty ? 0. : (x<cutoff ? -(1.-ft)*d : all-ft*d);
    }
};
}

extern "C" int midpoint_scan(
    I n, I m, I k, double lower, double width, double cutoff,
    const double* x, const double* y, const double* w, const double* fraction,
    const double* mass, const double* cdf, const double* area,
    const double* ft, const double* base, const double* empty, double* scores) {
    if (n < 1 || m < 1 || m > 1024 || k < 1 || k > 65536 || !(width > 0.)) return -1;
    std::fill(scores, scores+m*m*7, 0.);
    for (I i = 0; i < n; ++i) {
        const Histogram f{mass+i*k, cdf+i*(k+1), area+i*(k+1), k,
                          lower, width, cutoff, ft[i], base[i], empty[i]!=0.};
        const double* q = x+i*m;
        const double truth = std::abs(q[0]-y[i]);
        const bool large = y[i]>=cutoff;
        double a, b;
        f.loss(q[0], a, b);
        const double u = fraction[2*i], v = fraction[2*i+1];
        for (I j = 0; j < m; ++j) {
            for (I h = j; h < m; ++h) {
                const double z = .5*q[j]+.5*q[h];
                const double obs = (truth-std::abs(z-y[i]))*w[i];
                const double tail = large ? obs : 0.;
                double c, d;
                f.loss(z, c, d);
                const double exp = (a-c)*w[i], high = (b-d)*w[i];
                double* out = scores+7*(j*m+h);
                out[0] += obs;
                out[1] += tail;
                out[2] += exp;
                out[3] += high;
                out[4] += u*obs+(1.-u)*exp;
                out[5] += v*tail+(1.-v)*high;
                out[6] += u*tail+(1.-u)*high;
            }
        }
    }
    for (I i = 0; i < m; ++i) {
        for (I j = i+1; j < m; ++j) {
            const double* row = scores+(i*m+j)*7;
            std::copy(row, row+7, scores+(j*m+i)*7);
        }
    }
    return 0;
}
