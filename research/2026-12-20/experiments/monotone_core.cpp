// P120. Weighted absolute isotonic regression by convex slope updates.
// Keep the provenance of each jump to recover a feasible signed dual bound.
// The unrestricted case uses Rote's one-queue recurrence, grouping exact ties.
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <vector>

namespace {
struct Jump {
    double key, weight;
    int id;
    bool operator<(const Jump &other) const {
        return key < other.key || (key == other.key && id < other.id);
    }
};
struct Above {
    bool operator()(const Jump &a, const Jump &b) const { return b < a; }
};
using MaxHeap = std::priority_queue<Jump>;
using MinHeap = std::priority_queue<Jump, std::vector<Jump>, Above>;

void monotone(int n, const double *x, const double *y, const double *w,
              double low, double *out, double *p) {
    MaxHeap left;
    for (int i = 0, end; i < n; i = end) {
        end = i;
        double trim = 0.;
        do {
            if (w[end] > 0.) {
                left.push({y[end], 2.*w[end], end});
                trim += w[end];
            }
            ++end;
        } while (end < n && x[end] == x[i]);
        while (trim > 0. && !left.empty()) {
            Jump a = left.top();
            left.pop();
            double take = std::min(trim, a.weight);
            a.weight -= take;
            trim -= take;
            if (a.weight > 0.) left.push(a);
        }
        std::fill(out+i, out+end, left.empty() ? low : left.top().key);
    }
    for (int i = n-2; i >= 0; --i) out[i] = std::min(out[i], out[i+1]);
    while (!left.empty()) {
        const auto &a = left.top();
        p[a.id] -= a.weight;
        left.pop();
    }
}

void lipschitz(int n, const double *x, const double *y, const double *w,
               double k, double low, double *out, double *p) {
    MaxHeap left;
    MinHeap right;
    for (int i = 0; i < n; ++i) {
        // A step of width c=K*(x[i]-x[i-1]) replaces F(t) by its
        // minimum on [t-c,t]. This translates only the right hinges.
        double shift = k*(x[i]-x[0]);
        if (w[i] > 0.) {
            left.push({y[i], w[i], i});
            right.push({y[i]-shift, w[i], i});
        }
        while (!left.empty() && !right.empty()) {
            Jump a = left.top(), b = right.top();
            double l = a.key, r = b.key+shift;
            double err = 16.*std::numeric_limits<double>::epsilon()*
                         std::max({1., std::abs(l), std::abs(r), shift});
            if (l <= r+err) break;
            left.pop();
            right.pop();
            double take = std::min(a.weight, b.weight);
            if (a.weight > take) left.push({l, a.weight-take, a.id});
            if (b.weight > take) right.push({b.key, b.weight-take, b.id});
            left.push({r, take, b.id});
            right.push({l-shift, take, a.id});
        }
        out[i] = left.empty() ? low : left.top().key;
    }
    for (int i = n-2; i >= 0; --i) {
        double limit = k*(x[i+1]-x[i]);
        out[i] = std::clamp(out[i], out[i+1]-limit, out[i+1]);
    }
    while (!left.empty()) {
        const auto &a = left.top();
        p[a.id] -= a.weight;
        left.pop();
    }
}
}  // namespace

extern "C" int monotone_fit(int n, double k, const double *x,
                            const double *y, const double *w, double *fit, double *p) {
    if (n <= 0 || std::isnan(k) || k < 0.) return 1;
    for (int i = 0; i < n; ++i) {
        if (w[i] < 0. || !std::isfinite(2.*w[i]) || !std::isfinite(y[i]) ||
            !std::isfinite(x[i]) || (i && x[i] < x[i-1])) return 2;
        p[i] = w[i];
    }
    double low = *std::min_element(y, y+n);
    if (std::isinf(k)) monotone(n, x, y, w, low, fit, p);
    else {
        if (!std::isfinite(k*(x[n-1]-x[0]))) return 3;
        lipschitz(n, x, y, w, k, low, fit, p);
    }
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(fit[i]) || !std::isfinite(p[i])) return 4;
        p[i] = std::clamp(p[i], -w[i], w[i]);
    }
    return 0;
}
