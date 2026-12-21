// P100. Continuous scale sweep. Simple active-list implementation, not a hull tree.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include "expiry.hpp"
#include <vector>

namespace {
using Real = long double;
using threshold_time::Position;
struct Row {
    Real r, u, d, y, w;
    int group;
};

Real worst(const std::vector<Real>& totals, const double* sizes, int kind) {
    if (kind == 0) return std::accumulate(totals.begin(), totals.end(), Real(0));
    if (kind == 1) {
        Real events = 0;
        for (int j=0; j<int(totals.size()); ++j)
            events += totals[j] * (Real(sizes[0])/sizes[j]);
        return std::max(events, std::accumulate(totals.begin(), totals.end(), Real(0)));
    }
    Real v = totals.back();
    for (int j=int(totals.size())-2; j>=0; --j)
        v = totals[j] + (v > 0 ? v : v * (Real(sizes[j])/sizes[j+1]));
    return v;
}
} // namespace

// Inputs are validated in Python. Negative return codes indicate a failed invariant.
extern "C" int continuous_fit(int n, int m, int kind, double slope, double eps,
        const double* r, const double* u, const double* y, const double* w,
        const double* sizes, const int32_t* ix, double* at, double* value, int32_t* stats) {
    if (n <= 0 || m <= 0 || m > n || kind < 0 || kind > 2) return -1;
    try {
        const Real s = slope, gain = 1-2*Real(eps);
        std::vector<Row> rows;
        rows.reserve(n);
        for (int j=0; j<n; ++j) {
            if (ix[j] < 0 || ix[j] >= m) return -2;
            Real d = Real(u[j])-r[j];
            if (!(s*d < 1)) return -3;
            if (d > 0 && w[j] > 0) rows.push_back({r[j],u[j],d,y[j],w[j],ix[j]});
        }
        std::stable_sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
            return a.r < b.r;
        });
        std::vector<int> live;
        std::vector<Real> totals(m);
        Position base;
        Real frac = 1;
        int i = 0, count = 0, events = 0, trims = 0, peak = 0;
        const int length = int(rows.size());
        auto until = [&](const Row& a) {
            return threshold_time::ends(a.r, a.u, a.d, base, frac, s);
        };
        Position previous = -std::numeric_limits<Real>::infinity();
        while (i < length || !live.empty()) {
            Position z = i < length ? rows[i].r : std::numeric_limits<Real>::infinity();
            for (int j: live) {
                const Row& a = rows[j];
                z = std::min(z, until(a));
                if (a.y > previous && a.y < a.u) z = std::min(z, Position(a.y));
            }
            // Revisit the same point if a newly shortened exit rounds onto it.
            z = std::max(z, previous);
            if (!std::isfinite(z.high) || ++events > 4LL*length+2) return -4;
            while (i < length && rows[i].r <= z) live.push_back(i++);
            // The left side of z has already been certified. Work immediately to the right.
            auto ended = [&](int j) { return until(rows[j]) <= z; };
            live.erase(std::remove_if(live.begin(), live.end(), ended), live.end());
            peak = std::max(peak, int(live.size()));
            Real cut = frac == 1 ? 1 : std::min(Real(1), frac+s*(z-base));
            bool changed = false;
            while (!live.empty()) {
                std::fill(totals.begin(), totals.end(), Real(0));
                Real weight = 0, threshold = -1;
                for (int j: live) {
                    const Row& a = rows[j];
                    totals[a.group] += a.y <= z ? a.w : -gain*a.w;
                    weight += a.w;
                    threshold = std::max(threshold, (z-a.r)/a.d);
                }
                // Account for accumulation noise at exact ties. A separate sweep
                // audits the final predictions with the stored double-precision knots.
                if (worst(totals, sizes, kind) <= 1.e-13L*weight) break;
                if (threshold < 0 || threshold > cut+1.e-11L) return -5;
                cut = std::min(cut, threshold);
                changed = true;
                ++trims;
                int old = int(live.size());
                live.erase(std::remove_if(live.begin(), live.end(), [&](int j) {
                    const Row& a = rows[j];
                    return (z-a.r)/a.d >= cut;
                }), live.end());
                if (int(live.size()) >= old) return -6;
            }
            if (changed) {
                base = z;
                frac = cut;
                if (count && at[count-1] == double(z.high)) --count;
                if (count >= n || frac < 0 || frac > 1) return -7;
                at[count] = double(z.high);
                value[count++] = double(frac);
            }
            previous = z;
        }
        stats[0] = events;
        stats[1] = trims;
        stats[2] = peak;
        return count;
    } catch (...) {
        return -8;
    }
}
