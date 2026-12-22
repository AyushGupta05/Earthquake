// P257. Piecewise linear excess absolute loss for one shared label per event.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using Int = std::int64_t;

struct Step {
    double x, change;
};

struct Point {
    double x, value;
};

double evaluate(const double *path, Int n, double x) {
    if (x <= path[0]) return path[1];
    if (x >= path[3*(n-1)]) return path[3*(n-1)+1];
    Int l=0, r=n;
    while (r-l>1) {
        const Int m=l+(r-l)/2;
        if (x < path[3*m]) r=m;
        else l=m;
    }
    const double* k=path+3*l;
    return k[1]+k[2]*(x-k[0]);
}

Point peak(const double *path, Int n, double lo, double hi) {
    Point best{lo,evaluate(path,n,lo)};
    if (lo==hi) return best;
    const double right=evaluate(path,n,hi);
    if (right>best.value) best={hi,right};
    for (Int j=0; j<n; ++j) {
        const double *k=path+3*j;
        if (k[0]>=hi) break;
        if (k[0]>lo && k[1]>best.value) best={k[0],k[1]};
    }
    return best;
}
} // namespace

// offsets count original records. Two signed slope changes per record.
extern "C" int event_curves(Int n, Int groups, const Int* offsets, const double* a,
                            const double* b, const double* w, double* table) {
    if (n<=0 || groups<=0 || offsets[0]!=0 || offsets[groups]!=n) return 1;
    try {
        std::vector<Step> steps;
        for (Int g=0; g<groups; ++g) {
            const Int l=offsets[g], r=offsets[g+1];
            if (l<0 || r<=l || r>n) return 1;
            steps.clear();
            long double value=0., slope=0.;
            for (Int i=l; i<r; ++i) {
                steps.push_back({a[i],2.*w[i]});
                steps.push_back({b[i],-2.*w[i]});
                value+=w[i]*(a[i]-b[i]);
            }
            std::sort(steps.begin(),steps.end(),[](const Step& x, const Step& y) {
                return x.x<y.x;
            });
            double last=steps[0].x;
            double *out=table+6*l;
            for (const Step& step : steps) {
                value += slope*(step.x-last);
                slope += step.change;
                out[0]=step.x;
                out[1]=value;
                out[2]=slope;
                last=step.x;
                out+=3;
            }
        }
        return 0;
    } catch (...) {
        return 2;
    }
}

extern "C" int event_peaks(Int n, Int groups, const Int* offsets, const double* table,
                           Int count, const Int* which, const double* lo, const double* hi,
                           double* args, double* values) {
    if (n<=0 || groups<=0 || offsets[0]!=0 || offsets[groups]!=n) return 1;
    for (Int j=0; j<count; ++j) {
        const Int g=which[j];
        if (g<0 || g>=groups || lo[j]>hi[j]) return 1;
        const Int l=offsets[g], r=offsets[g+1];
        if (l<0 || r<=l || r>n) return 1;
        const Point p=peak(table+6*l, 2*(r-l), lo[j], hi[j]);
        if (!std::isfinite(p.value)) return 2;
        args[j]=p.x;
        values[j]=p.value;
    }
    return 0;
}
