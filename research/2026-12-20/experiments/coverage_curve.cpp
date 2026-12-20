// Compute the lower envelope of count-weighted paired absolute-error gains.
// The tree holds positive downward jumps of the derivative of a concave curve.
// A jump b at x subtracts b * (s-x)_+ from the initial straight line.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {
using Real = long double;

struct Node {
    Real x, b, mass, moment;
    std::uint64_t priority;
    int left = 0, right = 0;
    Real lazy = 1;
    Node(Real x_, Real b_, std::uint64_t p)
        : x(x_), b(b_), mass(b_), moment(b_*x_), priority(p) {}
};

class Curve {
    std::vector<Node> nodes;
    std::mt19937_64 generator{9137};
    Real slope = 0;
    int root = 0;

    void pull(int i) {
        Node& v = nodes[i];
        v.mass = nodes[v.left].mass + v.b + nodes[v.right].mass;
        v.moment = nodes[v.left].moment + v.b*v.x + nodes[v.right].moment;
    }

    void scale(int i, Real f) {
        if (!i) return;
        Node& v = nodes[i];
        v.mass *= f;
        v.moment *= f;
        v.b *= f;
        v.lazy *= f;
    }

    void push(int i) {
        Node& v = nodes[i];
        if (v.lazy != 1) {
            scale(v.left, v.lazy);
            scale(v.right, v.lazy);
            v.lazy = 1;
        }
    }

    // The first subtree contains all keys <= x. Keep duplicate keys.
    void split(int i, Real x, int& first, int& last) {
        if (!i) { first = last = 0; return; }
        push(i);
        if (nodes[i].x <= x) {
            first = i;
            split(nodes[i].right, x, nodes[i].right, last);
        } else {
            last = i;
            split(nodes[i].left, x, first, nodes[i].left);
        }
        pull(i);
    }

    int join(int a, int b) {
        if (!a || !b) return a ? a : b;
        if (nodes[a].priority > nodes[b].priority) {
            push(a);
            nodes[a].right = join(nodes[a].right, b);
            pull(a);
            return a;
        }
        push(b);
        nodes[b].left = join(a, nodes[b].left);
        pull(b);
        return b;
    }

    void insert(Real x, Real b) {
        if (!(b > 0 && x > 0 && x < 1)) return;
        int a, c;
        split(root, x, a, c);
        nodes.emplace_back(x, b, generator());
        root = join(join(a, static_cast<int>(nodes.size()-1)), c);
    }

    void walk(int i, double* knots, double* changes, int& k) {
        if (!i) return;
        push(i);
        walk(nodes[i].left, knots, changes, k);
        knots[k] = static_cast<double>(nodes[i].x);
        changes[k++] = static_cast<double>(nodes[i].b);
        walk(nodes[i].right, knots, changes, k);
    }

public:
    explicit Curve(int n) {
        nodes.reserve(2*static_cast<std::size_t>(n)+1);
        nodes.emplace_back(0, 0, 0);
    }

    void add(Real u, Real m, Real margin) {
        slope += m*((u>0 ? 1 : -1)-margin);
        insert(u, 2*m);
    }

    // Return the last nonnegative argument. At an interior crossing the
    // second component is the slope of the affine continuation to the right.
    std::pair<Real,Real> crossing() {
        if (slope < 0) return {0,slope};
        Real a = slope, b = 0;
        int i = root;
        while (i) {
            push(i);
            Node& v = nodes[i];
            Real next = a-nodes[v.left].mass;
            Real intercept = b+nodes[v.left].moment;
            if (next*v.x+intercept >= 0) {
                a = next-v.b;
                b = intercept+v.b*v.x;
                i = v.right;
            } else {
                i = v.left;
            }
        }
        if (a >= 0 || a+b >= 0) return {1,a};
        return {std::clamp(-b/a, Real(0), Real(1)), a};
    }

    Real earliest_peak() {
        if (slope <= 0) return 0;
        Real a = slope;
        Real x = 1;
        int i = root;
        while (i) {
            push(i);
            Node& v = nodes[i];
            Real next = a-nodes[v.left].mass;
            if (next <= 0) {
                x = v.x;
                i = v.left;
            } else if (next <= v.b) {
                return v.x;
            } else {
                a = next-v.b;
                i = v.right;
            }
        }
        return x;
    }

    // mode 0 allows every admissible ratio, 1 fixes rows, 2 fixes events.
    void reweight(Real rho, int mode) {
        if (mode == 1) return;
        if (mode == 2) {
            scale(root, rho);
            slope *= rho;
            return;
        }
        auto [x, right_slope] = crossing();
        if (x <= 0) return;
        slope *= rho;
        if (x >= 1) {
            scale(root, rho);
            return;
        }
        int a, b;
        split(root, x, a, b);
        scale(a, rho);
        root = join(a, b);
        insert(x, -(1-rho)*right_slope);
    }

    int save(double* info, double* keys, double* changes) {
        auto c = crossing();
        info[0] = static_cast<double>(slope);
        info[1] = static_cast<double>(c.first);
        info[2] = static_cast<double>(earliest_peak());
        int k = 0;
        walk(root, keys, changes, k);
        return k;
    }
};
} // namespace

// Rows sorted by descending cluster size. The caller provides room for 2*n
// knots and changes, and three return scalars. Never retain input pointers.
extern "C" int coverage(int n, const double* u, const double* mass, const int* size,
                         double margin, int mode, double* info, double* keys, double* changes) {
    if (n <= 0 || mode < 0 || mode > 2 || !(margin >= 0 && margin <= 1)) return -1;
    try {
        Curve z(n);
        for (int i = 0; i < n; ++i) {
            if (size[i] <= 0 || (i && size[i] > size[i-1]) ||
                !(u[i] >= 0 && u[i] <= 1) || !(mass[i] >= 0 && std::isfinite(mass[i])))
                return -1;
            if (i && size[i] < size[i-1])
                z.reweight(static_cast<Real>(size[i])/size[i-1], mode);
            z.add(u[i], mass[i], margin);
        }
        return z.save(info, keys, changes);
    } catch (...) {
        return -2;
    }
}
