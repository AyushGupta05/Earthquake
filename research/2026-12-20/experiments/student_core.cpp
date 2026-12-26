// P25. The one-sided derivative needed to solve each leaf problem. All
// features and probabilities come from the current training panel.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {
struct Slopes {
    int bins;
    double lower,step,t,mix;
    const double *row,*cdf;
    double value(std::size_t i,double x,double cost,bool at_right) const {
        double y=row[3*i+1], cut=row[3*i+2];
        double sign=(x>y || (x==y && at_right))?1.:(x<y?-1.:0.);
        double result=mix*sign*(y>=t?cost:1.);
        if(mix==1.) return result;
        double v=std::clamp((x-lower)/step,0.,static_cast<double>(bins));
        int j=std::min(static_cast<int>(v),bins-1);
        const double* c=cdf+i*(bins+1);
        double dm=2.*(c[j]+(v-j)*(c[j+1]-c[j]))-1.;
        double dh=x<t?cut-1.:dm-cut;
        return result+(1.-mix)*(dm+(cost-1.)*dh);
    }
};
}

extern "C" int gradients(int n,int d,int bins,double lower,double step,double t,double mix,
        const double* row,const double* cdf,const double* price,const double* x,double* out) {
    if(n<1 || d<1 || bins<1 || step<=0) return 1;
    Slopes f{bins,lower,step,t,mix,row,cdf};
    for(std::size_t i=0;i<static_cast<std::size_t>(n);++i) {
        for(int j=0;j<d;++j) out[i*d+j]=f.value(i,x[i*d+j],price[j],false);
    }
    return 0;
}

extern "C" int shifts(int n,int d,int bins,double lower,double step,double t,double mix,
        const double* row,const double* cdf,const double* price,const double* x,
        int k,const int* leaves,double cap,double ridge,int rounds,double* out) {
    if(n<1 || d<1 || bins<1 || k<1 || step<=0 || cap<=0 || ridge<0 || rounds<1) return 1;
    Slopes f{bins,lower,step,t,mix,row,cdf};
    try {
        const std::size_t m=static_cast<std::size_t>(k)*d;
        std::vector<double> lo(m,-cap),hi(m,cap),mass(m),g(m);
        for(std::size_t i=0;i<static_cast<std::size_t>(n);++i) {
            if (leaves[i]<0 || leaves[i]>=k) return 2;
            const double p=mix*(row[3*i+1]>=t)+(1.-mix)*(1.-row[3*i+2]);
            double* q=mass.data()+static_cast<std::size_t>(leaves[i])*d;
            for(int j=0;j<d;++j) q[j]+=row[3*i]*(1.+(price[j]-1.)*p);
        }
        for(int rep=0;rep<rounds;++rep) {
            for(std::size_t u=0;u<m;++u) {
                out[u]=(lo[u]+hi[u])*.5;
                g[u]=ridge*mass[u]*out[u];
            }
            for(std::size_t i=0;i<static_cast<std::size_t>(n);++i) {
                std::size_t loc=static_cast<std::size_t>(leaves[i])*d;
                for(int j=0;j<d;++j) {
                    double z=x[i*d+j]+out[loc+j];
                    if(!std::isfinite(z)) return 3;
                    g[loc+j]+=row[3*i]*f.value(i,z,price[j],true);
                }
            }
            for(std::size_t u=0;u<m;++u) {
                if(g[u]>=0.) hi[u]=out[u];
                else lo[u]=out[u];
            }
        }
        // The first bisection at zero ensures the near endpoint lies on
        // the segment from zero to an optimizer, including atoms at zero.
        for(std::size_t u=0;u<m;++u) {
            out[u]=(lo[u]>=0.)?lo[u]:hi[u];
            if(mass[u]==0.) out[u]=0.;
        }
    } catch(...) { return 4; }
    return 0;
}
