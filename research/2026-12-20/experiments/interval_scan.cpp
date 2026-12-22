// P205. Integrate a sequence of weighted one-sided absolute deviation minima.
// Events remove one left slope or add one right slope. The optimum moves
// from right to left in value space. The tree is keyed by the reference.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace {
using I = std::int64_t;

struct Sums {
    double s = 0., r = 0., sa = 0., ra = 0.;
    Sums operator+(const Sums& b) const {
        return {s+b.s, r+b.r, sa+b.sa, ra+b.ra};
    }
};

struct Tree {
    I base = 1;
    std::vector<Sums> nodes;
    const double* a;
    I n;
    Tree(I size, const double* values):a(values), n(size) {
        while (base < n) base *= 2;
        nodes.resize(2*base);
    }
    void insert(I i, double s, double r) {
        I k = base+i;
        nodes[k] = {s, r, s*a[i], r*a[i]};
        while (k > 1) {
            k /= 2;
            nodes[k] = nodes[k*2]+nodes[k*2+1];
        }
    }

    // Inputs have been rescaled to the unit interval. Find the first
    // breakpoint where cumulative right weight reaches remaining left weight.
    std::pair<double,double> minimum() const {
        if (nodes[1].r == 0.) return {nodes[1].s == 0. ? .5 : 1., 0.};
        if (nodes[1].s == 0.) return {0., 0.};
        Sums left, right;
        I p = 1;
        while (p < base) {
            const auto& low = nodes[2*p];
            const auto& high = nodes[2*p+1];
            if (left.r+low.r >= right.s+high.s) {
                right = right + high;
                p *= 2;
            } else {
                left = left + low;
                p = 2*p+1;
            }
        }
        const double y = a[std::min(n-1, p-base)];
        return {y, std::max(0., (right.sa-y*right.s)+(y*left.r-left.ra))};
    }
};
}

// Items must be in nondecreasing order of anchor. Initial state is 1 for
// donors, -1 for recipients and 0 otherwise. Events contain signed (index+1).
extern "C" int interval_scan(I n, I steps, const double* anchor, const double* w,
                              const I* start, const I* events, double* cut, double* value) {
    if (n < 1 || n > 20000000 || steps < 0 || steps > 2*n) return -1;
    try {
        Tree t(n,anchor);
        for (I i=0; i<n; ++i) {
            if (!(w[i] > 0.) || !std::isfinite(w[i]) || !(anchor[i] >= 0. && anchor[i] <= 1.) ||
                (i && anchor[i-1] > anchor[i]) || start[i] < -1 || start[i] > 1) return -2;
            t.insert(i, start[i]==1 ? w[i] : 0., start[i]==-1 ? w[i] : 0.);
        }
        for (I j=0; j<=steps; ++j) {
            const auto pair = t.minimum();
            cut[j] = pair.first;
            value[j] = pair.second;
            if (j == steps) break;
            const I e = events[j];
            if (e < -n || e > n || !e) return -3;
            const I i = (e > 0 ? e : -e)-1;
            const auto prev = t.nodes[t.base+i];
            if (prev.r || (e > 0) != (prev.s > 0.)) return -4;
            t.insert(i, 0., e > 0 ? 0. : w[i]);
        }
        return 0;
    } catch (...) {
        return -5;
    }
}
