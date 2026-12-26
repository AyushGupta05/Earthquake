// P170-172. Fixed rules in the order of restart.RULES. Inputs carry their
// contributions to the sum, normalized by a single group envelope.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using Index = std::int64_t;
constexpr int rules = 11;
constexpr double eta[] = {.25,.25,.25,.25,.0625,1.,.25};
constexpr int col[] = {0,1,2,3,0,0,0};

inline double radius(double s, Index n, double budget) {
    const double h=std::log(3./budget);
    const double u=std::min(double(n),s+h+std::sqrt(h*h+2.*s*h));
    return std::sqrt(2.*u*h)+2.*h/3.;
}

inline double penalty(double v) {
    const double z=std::log1p(v);
    return std::log(12.)+z+2.*std::log1p(z);
}

inline bool adaptive_skip(double z, double s, Index n) {
    // Any feasible v gives a lower bound on r(s).
    double l=std::min(s,double(n)), r=double(n);
    const double h=penalty(l);
    if (z<=std::sqrt(2.*l*h)+2.*h/3.) return false;
    if (r-std::sqrt(2.*r*penalty(r))>s) {
        for (int j=0;j<64;++j) {
            double v=(l+r)*.5;
            if (v-std::sqrt(2.*v*penalty(v))<=s) l=v;
            else r=v;
        }
    }
    return z>std::sqrt(2.*r*penalty(r))+2.*penalty(r)/3.;
}

inline double ratio(double z, double v, double factor) {
    if (z==0.) return 0.;
    if (v==0.) return 1.;
    return std::min(1.,z*std::sqrt(factor/v));
}

// Center the gain across the menu by the online sum of squared deviations.
inline double norm2(double value, const double* q, const double* expected, Index m) {
    const double base=std::abs(q[0]-value);
    double mean=0., sum=0.;
    for (Index j=0; j<m; ++j) {
        const double diff=base-std::abs(q[j]-value)-expected[j];
        const double delta=diff-mean;
        mean+=delta/(j+1);
        sum+=delta*(diff-mean);
    }
    return sum;
}
}

// Allocate output (orders,rules,m) and diagnostics (orders,rules,4).
// Output contains the addition to the sum of supplied vectors.
extern "C" int restart_scan(Index n, Index m, Index orders,
    const double* y, const double* model, const double* v, const Index* schedule,
    double* out, double* stats) {
    if (n<1 || m<1 || orders<1) return 1;
    try {
        std::vector<double> energy(n), gap(n*m), path(rules*m);
        for (Index i=0;i<n;++i) for (Index j=i*m;j<(i+1)*m;++j) {
            gap[j]=y[j]-model[j];
            energy[i]+=y[j]*y[j];
        }
        std::fill(out,out+orders*rules*m,0.);
        std::fill(stats,stats+orders*rules*4,0.);
        for (Index r=0;r<orders;++r) {
            std::array<double,4> cumulative{};
            std::array<double,rules> length{};
            std::array<bool,rules> paused{};
            std::fill(path.begin(),path.end(),0.);
            double s=0.;
            for (Index k=0;k<n;++k) {
                const Index i=schedule[r*n+k];
                if (i<0 || i>=n) return 2;
                for (int a=0;a<rules;++a) {
                    const double z=length[a];
                    bool stop=false;
                    double w=0.;
                    if (a<7) {
                        stop=a!=6 && z>radius(s,n,eta[a]/2.);
                        w=ratio(z,cumulative[col[a]],eta[a]/2.);
                    } else if (a==7) w=ratio(z,s,.25);
                    else if (a==8) stop=z>radius(s,n,.25);
                    else if (a==9) stop=adaptive_skip(z,s,n);
                    else stop=z>std::sqrt(s);
                    if (stop) w=1.;
                    const Index slot=r*rules+a;
                    double* log=stats+4*slot;
                    log[0]+=w;
                    log[1]+=stop;
                    log[2]+=paused[a] && !stop;
                    paused[a]=stop;
                    const double* diff=gap.data()+i*m;
                    double* add=out+slot*m;
                    double* position=path.data()+a*m;
                    double ss=0.;
                    for (Index j=0;j<m;++j) {
                        add[j]+=w*diff[j];
                        position[j]+=(1.-w)*diff[j];
                        ss+=position[j]*position[j];
                    }
                    length[a]=std::sqrt(ss);
                }
                // These quantities change even for a paused rule.
                for (int j=0;j<4;++j) cumulative[j]+=v[4*i+j];
                s+=energy[i];
            }
            for (int a=0;a<rules;++a) {
                double* log=stats+4*(r*rules+a);
                log[0]/=n;
                log[1]/=n;
                log[3]=length[a];
            }
        }
    } catch (...) { return 3; }
    return 0;
}

// P171 histogram integrals. For each recording, separately return overall
// and high-label (unconditional) traces for the menu law and histogram law.
// Row-major output (n,2,2) indexed by record, endpoint, variance type.
extern "C" int menu_scan(Index n, Index m, Index k, double lower, double width,
    double threshold, const double* actions, const double* probabilities,
    const double* expected, double* out) {
    if (n<1 || m<2 || k<1 || !(width>0.)) return 1;
    try {
        std::vector<double> sorted(m), zero(m,0.);
        std::fill(out,out+4*n,0.);
        for (Index i=0;i<n;++i) {
            const double *q=actions+i*m, *p=probabilities+i*k;
            const double *center=expected+i*2*m;
            std::copy(q,q+m,sorted.begin());
            std::sort(sorted.begin(),sorted.end());
            const double below=norm2(0.,zero.data(),center+m,m);
            double *value=out+4*i;
            for (Index bin=0;bin<k;++bin) {
                if (p[bin]==0.) continue;
                double left=lower+width*bin;
                const double right=lower+width*(bin+1);
                if (!(left<right)) return 2;
                while (left<right) {
                    auto next=std::upper_bound(sorted.begin(),sorted.end(),left);
                    const bool high=left>=threshold;
                    double end=next==sorted.end()?right:std::min(right,*next);
                    if (!high) end=std::min(end,threshold);
                    if (!(end>left)) return 3;
                    const double h=end-left, mid=left+h*.5;
                    const double count=double(next-sorted.begin());
                    const double slope2=4.*count*(m-count)/m;
                    // Interpolate on actual menu segments, not histogram bins.
                    // The average chord of a quadratic equals its chord at mid.
                    double correction=0.;
                    if (slope2>0.) {
                        const double l=high?std::max(threshold,*(next-1)):*(next-1);
                        const double r=high?*next:std::min(threshold,*next);
                        correction=slope2*(mid-l)*(r-mid);
                    }
                    const double exact=slope2*h*h/12.;
                    const double mass=p[bin]*(h/width);
                    const double all=norm2(mid,q,center,m);
                    value[0]+=mass*(all+correction);
                    value[1]+=mass*(all+exact);
                    if (high) {
                        const double top=norm2(mid,q,center+m,m);
                        value[2]+=mass*(top+correction);
                        value[3]+=mass*(top+exact);
                    } else {
                        value[2]+=mass*below;
                        value[3]+=mass*below;
                    }
                    left=end;
                }
            }
        }
    } catch (...) { return 4; }
    return 0;
}
