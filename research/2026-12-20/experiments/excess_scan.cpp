// P164–167. Integrate the trace of the conditional covariance of the
// centered absolute-loss vector. Combine with any number of simulated panels.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using Index = std::int64_t;

inline double norm2(double value, const double* q, const double* expected, Index m) {
    // Loss relative to action 0 and centered across actions. Use Welford's
    // identity to avoid cancellation at tied forecasts and large labels.
    const double base = std::abs(q[0]-value);
    double mean = 0., sum = 0.;
    for (Index j=0; j<m; ++j) {
        const double diff = base-std::abs(q[j]-value)-expected[j];
        const double delta = diff-mean;
        mean += delta/(j+1);
        sum += delta*(diff-mean);
    }
    return sum;
}
}

// probabilities, cumulatives and actions are row-major rectangular matrices.
// expected is (n,2,m), uniform is (states-1,n). State zero uses true y.
// out holds the actual gain vectors relative to action 0, in (states,2,m).
extern "C" int excess_scan(Index n, Index m, Index k, Index states,
    double lower, double width, double threshold, const double *y,
    const double *weights, const double *actions, const double *probabilities,
    const double *cumulatives, const double *expected, const double *uniform,
    double *out, double *sums, double *variance) {
    if (n<=0 || m<2 || k<1 || states<1 || !(width>0.)) return 1;
    try {
        std::fill(out,out+states*2*m,0.);
        std::fill(sums,sums+states*2,0.);
        std::fill(variance,variance+2,0.);
        std::vector<double> sorted(m), zero(m,0.);
        for (Index i=0; i<n; ++i) {
            const double *q=actions+i*m, *p=probabilities+i*k;
            const double *cdf=cumulatives+i*(k+1);
            const double *center=expected+i*2*m;
            const double wt=weights[i], wn=wt/n;
            std::copy(q,q+m,sorted.begin());
            std::sort(sorted.begin(),sorted.end());
            // If below threshold the uncentered high-gain vector vanishes.
            const double lowNorm=norm2(0.,zero.data(),center+m,m);
            for (Index bin=0; bin<k; ++bin) {
                if (p[bin]==0.) continue;
                double left=lower+width*bin;
                const double right=lower+width*(bin+1);
                while (left<right) {
                    auto next=std::upper_bound(sorted.begin(),sorted.end(),left);
                    double end=next==sorted.end()?right:std::min(right,*next);
                    if (threshold>left) end=std::min(end,threshold);
                    if (!(end>left)) return 2;
                    const double h=end-left, mid=left+.5*h;
                    const double count=double(next-sorted.begin());
                    // On a segment without actions, slopes of losses are
                    // +/-1. Squared length of the centered slope is 4r(m-r)/m.
                    const double correction=h*h*(count*(m-count)/m)/3.;
                    const double mass=p[bin]*(h/width)*wn*wn;
                    variance[0]+=mass*(norm2(mid,q,center,m)+correction);
                    variance[1]+=mass*(left>=threshold?
                        norm2(mid,q,center+m,m)+correction:lowNorm);
                    left=end;
                }
            }
            for (Index s=0; s<states; ++s) {
                double label=y[i];
                if (s) {
                    const double u=uniform[(s-1)*n+i];
                    if (!(0.<=u && u<1.)) return 3;
                    const auto cursor=std::upper_bound(cdf+1,cdf+k+1,u);
                    if (cursor==cdf+k+1) return 4;
                    Index bin=cursor-cdf-1;
                    // The final CDF is rounded to one. A trailing run of
                    // zero masses can otherwise be selected by rounding.
                    while (bin>0 && !(p[bin]>0.)) --bin;
                    if (!(p[bin]>0.)) return 5;
                    const double f=std::clamp((u-cdf[bin])/p[bin],0.,1.);
                    label=lower+width*(bin+f);
                }
                const bool high=label>=threshold;
                const double base=std::abs(q[0]-label);
                double *v=out+s*2*m;
                double mean=0., ss=0.;
                for (Index j=0; j<m; ++j) {
                    const double diff=base-std::abs(q[j]-label);
                    v[j]+=wn*diff;
                    if (high) v[m+j]+=wn*diff;
                    const double delta=diff-mean;
                    mean+=delta/(j+1);
                    ss+=delta*(diff-mean);
                }
                sums[2*s]+=wt*wt*ss;
                if (high) sums[2*s+1]+=wt*wt*ss;
            }
        }
    } catch (...) { return 6; }
    return 0;
}
