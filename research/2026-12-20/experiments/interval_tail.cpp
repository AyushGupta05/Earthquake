// P256. Paired expected shortfall with an interval for each common label.
// Input per row: closest and farthest reference losses, nearer endpoint loss,
// candidate loss at projection, farthest candidate loss. Row-major weights.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
using Index = std::size_t;
using Vec = std::vector<double>;
using Real = long double;
struct Pair {
    Real weight = 0., total = 0.;
    void add(Real w, Real x) {
        weight += w;
        total += w*x;
    }
};
struct Change {
    double strike;
    Index row;
    Index slot;
    bool rising;
};
struct Line {
    Real value, slope;
};

// Fenwick sums on reversed coordinates. Read a small tail directly instead
// of subtracting two large prefix sums. Each slot carries all populations.
struct Tree {
    Index m;
    Vec keys;
    std::vector<Pair> sums;

    void init(Index groups) {
        m = groups;
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        sums.resize((keys.size()+1)*m);
    }
    Index locate(double key) const {
        return std::lower_bound(keys.begin(), keys.end(), key)-keys.begin();
    }
    void update(Index slot, const double* w, int sign) {
        for (Index j = keys.size()-slot; j <= keys.size(); j += j&-j)
            for (Index i=0; i<m; ++i)
                sums[j*m+i].add(sign*w[i], keys[slot]);
    }
    void above(double t, double offset, std::vector<Pair>& out) const {
        auto end = std::upper_bound(keys.begin(), keys.end(), t,
            [offset](double a, double b){return a < b+offset;});
        for (Index j = keys.end()-end; j > 0; j -= j&-j)
            for (Index i=0; i<m; ++i) {
                const auto z = sums[j*m+i];
                out[i].weight += z.weight;
                out[i].total += z.total + (Real(offset)-t)*z.weight;
            }
    }
};

struct Sweep {
    Index m;
    const double *w, *x;
    double lo, hi;
    Tree trees[2];
    std::vector<Pair> tails, excess;
    std::vector<Line> lines;
    std::vector<Change> moves;
    std::vector<Index> active;

    Sweep(Index groups, const double *weights, const double *points, double l, double u):
        m(groups), w(weights), x(points), lo(l), hi(u), tails(m), excess(m), lines(2*m) {}

    void add(Index row, double when, bool rising, double intercept) {
        Tree& tree = trees[rising];
        moves.push_back({when, row, tree.keys.size(), rising});
        tree.keys.push_back(intercept);
    }
    void prepare(Index n, Vec& knots) {
        for (Index j=0; j<n; ++j) {
            const double *v = x+5*j;
            const double d=v[0], far=v[1], near=v[2], zero=v[3], final=v[4];
            knots.insert(knots.end(), {d, near, far});
            for (Index i=0; i<m; ++i) excess[i].add(w[j*m+i], d);

            // A(s) rises at speed one to the nearer endpoint when the
            // reference is inside. After that a second ramp can overtake it.
            const double middle = std::min(final, zero+(near-d));
            if (d < near) add(j, 0., true, zero);
            add(j, d < near ? near : 0., false, middle);
            if (final > middle && far > near) {
                double start = std::max(near, far-(final-middle));
                add(j, start, true, final-far);
                add(j, far, false, final);
            }
        }
        // Preserve insertion order on ties within one path.
        std::stable_sort(moves.begin(), moves.end(), [](const Change& a, const Change& b) {
            return a.strike < b.strike;
        });
        for (auto& t: trees) {
            Vec keys = t.keys;
            t.init(m);
            for (auto& u: moves)
                if (&trees[u.rising] == &t) u.slot = t.locate(keys[u.slot]);
        }
        active.resize(n, moves.size());
        std::sort(knots.begin(), knots.end());
        knots.erase(std::unique(knots.begin(), knots.end()), knots.end());
    }
    void advance(double strike, Index& next) {
        for (; next < moves.size() && moves[next].strike <= strike; ++next) {
            const Change& u = moves[next];
            const double* mass = w+u.row*m;
            Index& prev = active[u.row];
            if (prev < moves.size()) {
                const Change& v = moves[prev];
                trees[v.rising].update(v.slot, mass, -1);
            }
            trees[u.rising].update(u.slot, mass, 1);
            prev = next;
        }
    }
    // Right derivative of max_i max_{p in {lo,hi}} [t-s+(G_i(t)-C_i(s))/p].
    Line evaluate(double s, double t) {
        std::fill(tails.begin(), tails.end(), Pair{});
        trees[0].above(t, 0., tails);
        trees[1].above(t, s, tails);
        Line best{-std::numeric_limits<Real>::infinity(), 0.};
        for (Index i=0; i<m; ++i) {
            const Real gap = tails[i].total - (excess[i].total-s*excess[i].weight);
            for (Index k=0; k<2; ++k) {
                const double p = k ? hi : lo;
                const Line z{Real(t)-s+gap/p, 1.-tails[i].weight/p};
                lines[2*i+k] = z;
                if (z.value > best.value ||
                    (z.value == best.value && z.slope > best.slope)) best = z;
            }
        }
        return best;
    }
    Real solve(double s, double top) {
        // Bracket an optimum with consecutive coordinates from the two
        // trees. Unoccupied coordinates only subdivide affine intervals.
        double left=0., right=top;
        for (Index i=0; i<2; ++i) {
            const Vec& keys = trees[i].keys;
            const double shift = i ? s : 0.;
            Index a=0, b=keys.size();
            while (a<b) {
                const Index h=a+(b-a)/2;
                const double t=keys[h]+shift;
                if (t < left) { a=h+1; continue; }
                if (t > right) { b=h; continue; }
                if (evaluate(s,t).slope < 0.) { a=h+1; left=t; }
                else { b=h; right=t; }
            }
        }
        const double mid = left+(right-left)/2;
        if (mid <= left || mid >= right)
            return std::min(evaluate(s,left).value, evaluate(s,right).value);
        // Minimize the largest affine piece exactly on [left,right].
        // The dual uses either one line with a boundary or two opposing slopes.
        evaluate(s,mid);
        Real best = -std::numeric_limits<Real>::infinity();
        for (const Line& f : lines) {
            best = std::max(best, f.value+f.slope*((f.slope < 0. ? right : left)-mid));
            if (f.slope < 0.)
                for (const Line& g : lines) if (g.slope > 0.)
                    best = std::max(best, (g.slope*f.value-f.slope*g.value)/(g.slope-f.slope));
        }
        return best;
    }
    void run(Index n, double *result) {
        Vec knots;
        prepare(n,knots);
        std::vector<Index> order(n);
        double top=0.;
        for (Index j=0; j<n; ++j) {
            order[j]=j;
            top=std::max(top, x[5*j+4]);
        }
        std::sort(order.begin(),order.end(),[this](Index a,Index b){return x[5*a]<x[5*b];});
        Index next=0, entry=0;
        Real maximum=-std::numeric_limits<Real>::infinity();
        for (const double s : knots) {
            advance(s,next);
            while (entry<n && x[5*order[entry]] <= s) {
                const Index j=order[entry++];
                for (Index i=0; i<m; ++i) excess[i].add(-w[j*m+i], x[5*j]);
            }
            if (entry==n) std::fill(excess.begin(), excess.end(), Pair{});
            const Real score=solve(s,top);
            if (score > maximum) { maximum=score; result[1]=s; }
        }
        result[0]=maximum;
        result[2]=knots.size();
    }
};
} // namespace

extern "C" int interval_tail(std::int64_t n, std::int64_t m, const double* points,
                             const double* weights, double lo, double hi, double* out) {
    if (n<=0 || m<=0 || !(0.<lo && lo<=hi && hi<=1.)) return 1;
    try {
        Sweep(m,weights,points,lo,hi).run(n,out);
        return std::isfinite(out[0]) && std::isfinite(out[1]) ? 0 : 2;
    } catch (...) {
        return 3;
    }
}
