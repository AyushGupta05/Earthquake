// P159. Observed assignment is the initial state. All arrays are row-major.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
using Index = std::int64_t;
inline double distance(double a, double b) { return std::abs(a-b); }
}

// For each step output all ordinary, high and single-insertion contrasts.
// w sums to n. prob is the strictly positive n x k compatibility table.
// ins[i*k+c] is the normalized likelihood ratio for replacing bin c in row i.
extern "C" int assignment_scan(Index n, Index m, Index k, Index states, double threshold,
    const double *y, const Index *cell, const double *w, const double *actions,
    const double *prob, const double *ins, const Index *order, const double *uniform,
    double *out, double *info) {
    if (n<1 || m<2 || k<1 || states<1) return 1;
    try {
        std::vector<Index> ix(n);
        std::iota(ix.begin(),ix.end(),0);
        for (Index i=0; i<n; ++i) if (cell[i]<0 || cell[i]>=k) return 2;
        for (Index step=0; step<states; ++step) {
            Index swapped=0, changed=0, crosses=0;
            if (step>0) {
                const Index *pairs=order+(step-1)*n;
                const double *u=uniform+(step-1)*(n/2);
                for (Index p=0; p<n/2; ++p) {
                    const Index i=pairs[p*2], j=pairs[p*2+1];
                    if (i<0 || j<0 || i>=n || j>=n) return 3;
                    const Index a=cell[ix[i]], b=cell[ix[j]];
                    const double stay=prob[i*k+a]*prob[j*k+b];
                    const double move=prob[i*k+b]*prob[j*k+a];
                    if (!(stay>0 && move>0 && std::isfinite(stay+move))) return 4;
                    if (u[p]<move/(stay+move)) {
                        swapped++;
                        changed+=y[ix[i]]!=y[ix[j]];
                        crosses+=(y[ix[i]]>=threshold)!=(y[ix[j]]>=threshold);
                        std::swap(ix[i],ix[j]);
                    }
                }
            }
            double *v=out+step*3*m;
            std::fill(v,v+3*m,0.);
            double mass=0., above=0., place=0.;
            for (Index i=0; i<n; ++i) {
                const double *a=actions+i*m;
                const Index j=ix[i];
                const double label=y[j], base=distance(a[0],label);
                const double weight=w[i]/n, q=weight*ins[i*k+cell[j]];
                const double anchor=distance(a[0],threshold);
                const bool high=label>=threshold;
                mass+=q;
                above+=high;
                if (high) place+=weight;
                for (Index col=1; col<m; ++col) {
                    const double gain=weight*(base-distance(a[col],label));
                    v[col]+=gain;
                    if (high) v[m+col]+=gain;
                    v[2*m+col]+=q*(anchor-distance(a[col],threshold));
                }
            }
            double *s=info+6*step;
            s[0]=swapped; s[1]=changed; s[2]=crosses;
            s[3]=mass; s[4]=above; s[5]=place;
        }
    } catch (...) { return 5; }
    return 0;
}
