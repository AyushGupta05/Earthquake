// Small numerical kernels for P24. All rows are independent. The Python
// boundary validates and pins contiguous inputs before calling these routines.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {
struct Piece {
    double m,h,dm,dh;
};

// Exact posterior expected increments relative to the constant action T.
inline Piece expected(const double* c, const double* area, int bins, double x, double step,
                      double lower, double t, double Ft, double It) {
    double v=std::clamp((x-lower)/step,0.,static_cast<double>(bins));
    int j=std::min(static_cast<int>(v),bins-1);
    double u=v-j;
    double fx=c[j]+u*(c[j+1]-c[j]);
    double integral=area[j]+step*u*.5*(c[j]+fx)+std::max(x-(lower+step*bins),0.);
    double m=2.*(integral-It)-(x-t), d=2.*fx-1.;
    if(x<t) return {m, -(1.-Ft)*(x-t), d, -(1.-Ft)};
    return {m,m-Ft*(x-t), d,d-Ft};
}

struct Law {
    int bins;
    double step, lower, t, mix, prior;
    const double *cdf, *area, *row;
    Piece one(std::size_t i,double x) const {
        std::size_t pos=i*(bins+1);
        Piece u=expected(cdf+pos,area+pos,bins,x,step,lower,t,row[4*i+2],row[4*i+3]);
        return u;
    }
};
}

// The analytic gradients give lower bounds on the full convex comparator via
// linearization. In the empirical atom, clipped slopes add an explicit slack.
extern "C" int score_linear(int n,int d,int bins,double step,double lower,double t,
        double mix,double prior,const double* cdf,const double* area,const double* row,
        const double* x,const double* alpha,double delta,double* out) {
    if(n<1 || d<1 || bins<1 || step<=0 || prior<=0 || delta<=0) return 1;
    Law law{bins,step,lower,t,mix,prior,cdf,area,row};
    std::fill(out,out+6+2*d,0.);
    double *gm=out+6,*gh=gm+d;
    for(std::size_t i=0;i<static_cast<std::size_t>(n);++i) {
        const double* votes=x+i*d;
        double z=0.;
        for(int j=0;j<d;++j) z+=alpha[j]*votes[j];
        if(!std::isfinite(z)) return 2;
        const double weight=row[4*i], y=row[4*i+1];
        const bool high=y>=t;
        double e=z-y, exact=std::abs(e), slope=std::clamp(e/delta,-1.,1.);
        double slack=exact-e*slope;
        // Smooth absolute loss, differing by <=delta/2. Subtract the
        // unsmoothed loss at the threshold for both objectives.
        double smooth=exact<delta ? (.5*delta+.5*e*slope) : exact;
        double obs=weight*mix, pred=weight*(1.-mix);
        Piece p=law.one(i,z);
        double m=pred*p.m+obs*(exact-std::abs(t-y));
        double h=(pred*p.h+(high?obs*(exact-std::abs(t-y)):0.))/prior;
        out[0]+=m;
        out[1]+=h;
        out[2]+=m+obs*(smooth-exact);
        out[3]+=h+(high?obs*(smooth-exact)/prior:0.);
        out[4]+=obs*slack;
        out[5]+=high?obs*slack/prior:0.;
        double dm=pred*p.dm+obs*slope,dh=(pred*p.dh+(high?obs*slope:0.))/prior;
        for(int j=0;j<d;++j) {
            double r=votes[j];
            gm[j]+=dm*r;
            gh[j]+=dh*r;
        }
    }
    return 0;
}

// Return both actual mean losses, relative to T, for each action column.
extern "C" int score_actions(int n,int d,int bins,double step,double lower,double t,
        double mix,double prior,const double* cdf,const double* area,const double* row,
        const double* x,double* out) {
    if(n<1 || d<1 || bins<1 || step<=0 || prior<=0) return 1;
    Law law{bins,step,lower,t,mix,prior,cdf,area,row};
    std::fill(out,out+2*d,0.);
    for(std::size_t i=0;i<static_cast<std::size_t>(n);++i) {
        double w=row[4*i], y=row[4*i+1], obs=w*mix, pred=w*(1.-mix);
        for(int j=0;j<d;++j) {
            double z=x[i*d+j];
            if(!std::isfinite(z)) return 2;
            Piece p=law.one(i,z);
            double v=obs*(std::abs(z-y)-std::abs(t-y));
            out[j]+=pred*p.m+v;
            out[d+j]+=(pred*p.h+(y>=t?v:0.))/prior;
        }
    }
    return 0;
}

// Increasing weighted projection for two complementary weight vectors.
extern "C" int price_bracket(int n,int d,double t,const double* x,const double* low,
                       const double* high,double* out) {
    if(n<1 || d<1) return 1;
    try {
        std::vector<double> mass(d),sum(d);
        std::vector<int> first(d);
        for(std::size_t i=0;i<static_cast<std::size_t>(n);++i) {
            const double *a=x+i*d;
            double *z=out+i*d;
            bool sorted=true;
            for(int j=1;j<d;++j) sorted&=a[j]>=a[j-1];
            if(sorted) {
                std::copy(a,a+d,z);
                continue;
            }
            for(int mode=0;mode<2;++mode) {
                const double *w=mode?high:low;
                int len=0;
                for(int j=0;j<d;++j) {
                    first[len]=j;
                    mass[len]=w[j];
                    sum[len]=a[j]*w[j];
                    ++len;
                    while(len>=2 && sum[len-2]*mass[len-1]>sum[len-1]*mass[len-2]) {
                        sum[len-2]+=sum[len-1];
                        mass[len-2]+=mass[len-1];
                        --len;
                    }
                }
                for(int j=0;j<len;++j) {
                    int stop=j+1<len ? first[j+1] : d;
                    double val=(first[j]+1==stop)?a[first[j]]:sum[j]/mass[j];
                    for(int q=first[j];q<stop;++q) {
                        if(!mode) z[q]=std::min(t,val);
                        else z[q]=std::max(z[q],val);
                    }
                }
            }
            for(int j=1;j<d;++j) {
                if(z[j]+1.e-8<z[j-1]) return 3;
                z[j]=std::max(z[j],z[j-1]);
            }
        }
    } catch(...) { return 2; }
    return 0;
}
