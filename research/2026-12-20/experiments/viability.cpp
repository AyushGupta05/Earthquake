// Accelerated sequential scan. All arrays are checked before calling from Python.
// Prices and priority indices sorted in increasing order, highest priority first.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

extern "C" int scan(int n, int m, int k, const double* c, const double* dc,
    const double* a, double beta, int conservative, const int* start, const int* rank,
    const double* credit, const double* sizes, const double* target, double* result) {
    std::vector<double> w(m*k), gain(m), opt(m), deficit(m*k), value(k);
    double money=0., cash=0.;
    for (int t=0; t<n; ++t) {
        const double* d=sizes+t*k;
        const int q=rank[t];
        if (start[t]) {
            std::fill(w.begin(),w.end(),0.);
            std::fill(gain.begin(),gain.end(),0.);
            money=cash=0.;
        }
        money+=credit[t];
        cash+=credit[t];
        double total=0., expense=0., base=0., required=0.;
        for (int i=0; i<k; ++i) {
            total+=d[i];
            expense+=c[i]*d[i];
            value[i]=expense;
        }
        for (int j=0; j<m; ++j) {
            double prefix=0.;
            for (int i=0; i<k; ++i) {
                const int h=j*k+i;
                double& stored=w[h];
                if (j>=q) {
                    const double add=std::min(money-stored,value[i]);
                    if (conservative) required+=beta*a[i]*add;
                    stored=std::min(money,stored+add);
                }
                // Prefix is the contribution from strictly cheaper prices.
                const double gap=beta*(money/c[i]+prefix)-gain[j];
                if (conservative) base+=beta*c[i]*a[i]*(money-stored);
                else if (j<q) base+=dc[i]*std::max(0.,gap);
                else deficit[h]=gap;
                prefix+=a[i]*stored;
            }
            opt[j]=prefix;
            if (!conservative && j>=q) required=std::max(required,beta*prefix-gain[j]);
        }
        if (required>total+1.e-8) return t+1;
        double x=std::min(total,std::max(required,target[t]));
        double reserve=0., paid=0.;
        const int limit=2*k*(m+1)+8;
        for (int attempt=0; ; ++attempt) {
            // A supporting line separates any infeasible proposal from
            // the full feasible interval. Its intercept moves toward the
            // closest endpoint, skipping at least one knot unless finished.
            double slope=0., left=x;
            paid=0.;
            for (int i=0; i<k; ++i) {
                const double v=std::min(left,d[i]);
                paid+=c[i]*v;
                slope=c[i];
                left-=v;
                if (left<=0.) break;
            }
            reserve=base;
            if (!conservative) {
                for (int j=q; j<m; ++j) {
                    for (int i=0; i<k; ++i) {
                        const double extra=deficit[j*k+i]-x;
                        if (extra>0.) {
                            reserve+=extra*dc[i];
                            slope-=dc[i];
                        }
                    }
                }
            }
            const double excess=paid+reserve-cash;
            if (excess<=2.e-12*std::max(1.,money)) break;
            if (attempt>limit || std::abs(slope)<1.e-14) return t+1;
            x=std::min(total,std::max(required,x-excess/slope));
        }
        cash=std::max(0.,cash-paid);
        for (int j=q; j<m; ++j) gain[j]+=x;
        double ratio=std::numeric_limits<double>::infinity(), mass=0.;
        for (int j=0; j<m; ++j) {
            if (opt[j]>1.e-8) ratio=std::min(ratio,gain[j]/opt[j]);
            if (beta*opt[j]-gain[j]>1.e-8) return t+1;
            mass+=opt[j];
        }
        double* out=result+t*8;
        out[0]=x;
        out[1]=paid;
        out[2]=cash;
        out[3]=reserve;
        out[4]=required;
        out[5]=ratio;
        out[6]=opt[m-1];
        out[7]=mass;
    }
    return 0;
}
