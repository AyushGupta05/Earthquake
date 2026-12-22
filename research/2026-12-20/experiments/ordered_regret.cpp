// P236. Decisions on five histograms at arbitrary costs and cut points.
// Loss is absolute distance in bin units, with all mass at the centers.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
constexpr int laws = 5, capacity = 256;
using i64 = std::int64_t;
struct Line {
    double val, slope;
};

struct Hist {
    double c[capacity + 1], m[capacity + 1];
    int n;
    void prepare(int bins, const double* q) {
        n = bins;
        c[0] = m[0] = 0.;
        for (int j = 0; j < bins; ++j) {
            c[j+1] = c[j] + q[j];
            m[j+1] = m[j] + j*q[j];
        }
    }
};

struct Risk {
    const Hist* h;
    int cut;
    double extra, total, best;

    // A common additive constant is omitted from all actions for this law.
    Line local(int j) const {
        const int end = j+1;
        const double mass = h->c[end] + extra*(h->c[end]-h->c[std::min(end,cut)]);
        const double moment = h->m[end] + extra*(h->m[end]-h->m[std::min(end,cut)]);
        const double d = 2.*mass-total;
        return {j*d-2.*moment, d};
    }

    void fit(const Hist& base, int threshold, double price) {
        h = &base;
        cut = threshold;
        extra = price-1.;
        const double low = h->c[cut];
        total = h->c[h->n]+extra*(h->c[h->n]-low);
        double target = .5*total;
        if (target > low) target = low+(target-low)/price;
        const int q = static_cast<int>(std::lower_bound(h->c+1, h->c+h->n+1, target)-(h->c+1));
        best = local(std::min(q,h->n-1)).val;
    }

    Line excess(int j, bool normalized) const {
        const auto t = local(j);
        const double scale = normalized ? 1./total : 1.;
        return {std::max(0.,t.val-best)*scale, t.slope*scale};
    }
};

// On an interval each of the three objectives is a maximum of affine
// functions. For the sum of the largest two use all ten unordered pairs.
struct Envelope {
    std::array<Line,10> lines;
    int count;
    void fill(const Risk* risks, int j, bool normalized, int rule) {
        Line z[laws];
        for (int i = 0; i < laws; ++i) z[i] = risks[i].excess(j,normalized);
        count = 0;
        if (rule == 0) {
            Line total{0.,0.};
            for (const auto& v : z) { total.val += v.val; total.slope += v.slope; }
            lines[count++] = total;
        } else if (rule == 1) {
            for (const auto& v : z) lines[count++] = v;
        } else {
            for (int i = 0; i < laws; ++i) for (int k = 0; k < i; ++k)
                lines[count++] = {z[i].val+z[k].val,z[i].slope+z[k].slope};
        }
    }

    bool reached() const {
        double up = -std::numeric_limits<double>::infinity(), down = up;
        for (int i = 0; i < count; ++i) {
            const auto& v = lines[i];
            double& peak = v.slope >= 0. ? up : down;
            peak = std::max(peak,v.val+v.slope);
        }
        return up >= down;
    }

    double offset() const {
        // Earliest location where one nondecreasing line dominates every
        // decreasing one. A minimizer at a boundary clips to that boundary.
        double best = 1.;
        for (int i = 0; i < count; ++i) if (lines[i].slope >= 0.) {
            double last = 0.;
            for (int j = 0; j < count; ++j) if (lines[j].slope < 0.)
                last = std::max(last, (lines[j].val-lines[i].val)/(lines[i].slope-lines[j].slope));
            best = std::min(best,last);
        }
        return best;
    }
};

double solve(const Risk* risks, int bins, bool normalized, int rule) {
    int lo = 0, hi = bins-2;
    Envelope e;
    while (lo < hi) {
        const int j = (lo+hi)/2;
        e.fill(risks,j,normalized,rule);
        if (e.reached()) hi = j;
        else lo = j+1;
    }
    e.fill(risks,lo,normalized,rule);
    return lo+e.offset();
}
}  // namespace

extern "C" int ordered_regret(i64 n, i64 bins, i64 nt, i64 nk, const double* probability,
                              const i64* thresholds, const double* prices, double* out) {
    if (bins < 2 || bins > capacity || n < 1 || nt < 1 || nk < 1) return 1;
    for (i64 t = 0; t < nt; ++t)
        if (thresholds[t] < 0 || thresholds[t] > bins) return 2;
    for (i64 k = 0; k < nk; ++k)
        if (!std::isfinite(prices[k]) || prices[k] < 1.) return 3;

    Hist hist[laws];
    Risk risks[laws];
    for (i64 i = 0; i < n; ++i) {
        for (int a = 0; a < laws; ++a) {
            hist[a].prepare(static_cast<int>(bins),probability);
            probability += bins;
        }
        for (i64 t = 0; t < nt; ++t) for (i64 k = 0; k < nk; ++k) {
            for (int a = 0; a < laws; ++a)
                risks[a].fit(hist[a],static_cast<int>(thresholds[t]),prices[k]);
            for (int norm = 0; norm < 2; ++norm)
                for (int rule = 0; rule < 3; ++rule)
                    *out++ = solve(risks,static_cast<int>(bins),norm != 0,rule);
        }
    }
    return 0;
}
