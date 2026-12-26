// P32. Exact knot sweep for a continuous stop-loss band under varying coverage.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace {
struct Entry {
    double loss, weight;
    int group;
};
}

// threshold order is descending. The upper bound includes the residual of the
// final fractional solve, apart from ordinary floating point roundoff.
extern "C" int profiled_stop(int n,int d,int k,const int* group,const double* mass,
    const double* sizes,const double* reference,const double* proposed,
    const double* thresholds,double* report) {
    if(n<1||d<1||k<1) return 1;
    try {
        std::vector<Entry> events;
        std::vector<double> denom(d),mom(d),rate(d),step(d,1.),scale(d,1.);
        double lowest=thresholds[k-1];
        for(int j=1;j<d;++j) {
            if(!(sizes[j]>sizes[j-1])) return 2;
            step[j]=sizes[j-1]/sizes[j];
        }
        if(!(sizes[0]>0.)) return 2;
        for(int i=0;i<n;++i) {
            int j=group[i];
            if(j<0||j>=d||!(mass[i]>0.)) return 3;
            denom[j]+=mass[i];
            if(proposed[i]>lowest) events.push_back({proposed[i],mass[i],j});
            if(reference[i]>lowest) events.push_back({reference[i],-mass[i],j});
        }
        std::sort(events.begin(),events.end(),[](Entry a,Entry b){return a.loss>b.loss;});
        double min_mass=0.;
        for(int j=0;j<d;++j) min_mass+=denom[j]*sizes[0]/sizes[j];
        if(!(min_mass>0.)) return 4;
        // Dinkelbach steps. Zero may be above the maximum, in which
        // case the first call still returns a feasible ratio.
        double price=0.;
        for(int it=1;it<=100;++it) {
            std::size_t pos=0;
            std::fill(mom.begin(),mom.end(),0.);
            std::fill(rate.begin(),rate.end(),0.);
            double best=-std::numeric_limits<double>::infinity();
            double val=0.,h=0.;
            for(int l=0;l<k;++l) {
                double t=thresholds[l];
                if(l&&t>=thresholds[l-1]) return 5;
                while(pos<events.size()&&events[pos].loss>t) {
                    const Entry& e=events[pos++];
                    mom[e.group]+=e.weight*e.loss;
                    rate[e.group]+=e.weight;
                }
                double u=0.;
                for(int j=d-1;j>=0;--j) {
                    u+=mom[j]-t*rate[j]-price*denom[j];
                    scale[j]=(u>=0.)?1.:step[j];
                    u*=scale[j];
                }
                if(u>best) {
                    double den=0.,wt=1.;
                    for(int j=0;j<d;++j) {
                        wt*=scale[j]; den+=wt*denom[j];
                    }
                    h=t; best=u; val=price+best/den;
                }
            }
            double upper=price+std::max(0.,best)/min_mass;
            if(!std::isfinite(upper)||!std::isfinite(val)) return 6;
            // If price was above the answer, take the first feasible step.
            if(upper-val<=2.e-12*std::max(1.,std::abs(val))) {
                report[0]=h; report[1]=val; report[2]=upper; report[3]=it;
                return 0;
            }
            price=val;
        }
    } catch(...) {return 7;}
    return 8;
}
