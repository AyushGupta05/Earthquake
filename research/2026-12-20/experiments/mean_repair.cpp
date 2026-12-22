// P271. Greatest convex minorant and exact coherent cutoff adjustment.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {
using Row = std::vector<double>;

void minorant(const Row& x, Row& y, std::vector<int>& hull) {
    const int n = static_cast<int>(x.size());
    int size = 0;
    for (int j = 0; j < n; ++j) {
        while (size > 1) {
            const int l = hull[size-2], i = hull[size-1];
            if ((y[i]-y[l])*(x[j]-x[i]) < (y[j]-y[i])*(x[i]-x[l])) break;
            --size;
        }
        hull[size++] = j;
    }
    for (int j = 1; j < size; ++j) {
        const int l = hull[j-1], h = hull[j];
        for (int i = l+1; i < h; ++i) {
            const double fraction = (x[i]-x[l])/(x[h]-x[l]);
            y[i] = y[l]+fraction*(y[h]-y[l]);
        }
    }
}

// x, f, low and high already use the unique abscissas.
int one(const Row& x, Row& f, double mu, double initial, int c, Row& low, Row& high,
        std::vector<int>& hull, double* report) {
    const int last = static_cast<int>(x.size())-1;
    if (last < 2 || c <= 0 || c >= last || mu < x[0] || mu > x[last]
        || initial < 0. || initial > 1.) return 1;
    for (int i = 0; i <= last; ++i) {
        const double floor = std::max(0., mu-x[i]);
        const double chord = (mu-x[0])*((x[last]-x[i])/(x[last]-x[0]));
        f[i] = std::max(floor, std::min(chord, f[i]));
    }
    f[0] = mu-x[0];
    f[last] = 0.;
    minorant(x, f, hull);
    const double threshold = x[c], floor_c = std::max(0., mu-threshold);
    const double w = std::max(0., 2.*f[c]+(threshold-mu));
    double shift = 0.;
    int direction = 0;
    for (int i = 0; i <= last; ++i) {
        if (i == c) continue;
        const double d = x[i]-threshold;
        const double q = (i > 0 && i < last) ? 1. : 0.;
        const double a = (f[c]-f[i]-initial*d)/(std::abs(d)+(1.+q)*w);
        const double b = (floor_c-f[i]-initial*d)/(std::abs(d)+q*w);
        const double value = std::max(a, b);
        if (value > shift) {
            shift = value;
            direction = d > 0. ? 1 : -1;
        }
    }
    const double s = std::clamp(initial+direction*shift, 0., 1.);
    const double radius = w*shift;
    const double bottom = std::max(floor_c, f[c]-radius);
    double top = f[c]+radius;
    for (int i = 0; i <= last; ++i) {
        const double offset = s*(x[i]-threshold);
        low[i] = std::max({0., mu-x[i], f[i]-radius, bottom-offset});
        high[i] = (i == 0 || i == last) ? f[i] : f[i]+radius;
        top = std::min(top, high[i]+offset);
    }
    high[c] = std::max(bottom, top);
    minorant(x, high, hull);
    low[0] = high[0] = mu-x[0];
    low[last] = high[last] = 0.;
    report[0] = s;
    report[1] = radius;
    report[2] = w;
    return 0;
}
}

extern "C" int repair(std::size_t n, int m, const double* nodes, const double* calls,
                      const double* mu, const double* initial, const int* cut,
                      double* shaped, double* low, double* high, double* reports) {
    if (m < 3 || n == 0) return 1;
    Row x, f, a(m), b(m);
    std::vector<int> index(m), hull(m);
    x.reserve(m);
    f.reserve(m);
    for (std::size_t j = 0; j < n; ++j) {
        if (cut[j] < 0 || cut[j] >= m) return 1;
        x.clear();
        f.clear();
        const std::size_t p = j*static_cast<std::size_t>(m);
        for (int i = 0; i < m; ++i) {
            const double u = nodes[p+i], v = calls[p+i];
            if (!x.empty() && u < x.back()) return 1;
            if (x.empty() || u != x.back()) {
                x.push_back(u);
                f.push_back(v);
            } else {
                f.back() = std::min(f.back(), v);
            }
            index[i] = static_cast<int>(x.size())-1;
        }
        if (one(x, f, mu[j], initial[j], index[cut[j]], a, b, hull, reports+3*j)) return 1;
        for (int i = 0; i < m; ++i) {
            shaped[p+i] = f[index[i]];
            low[p+i] = a[index[i]];
            high[p+i] = b[index[i]];
        }
    }
    return 0;
}
