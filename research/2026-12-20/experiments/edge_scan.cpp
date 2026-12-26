// P156. One ordered pass over groups and all pairs, without a dense projector.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using Vec = std::vector<double>;
double sq(double x) { return x*x; }

struct Fit {
    double q=0, c=0, m=0;
    double previous() const {
        return q+m>0 ? std::clamp((c+m)/(q+m), 0., 1.) : 1.;
    }
    // Both numerator and denominator scale quadratically in the input units.
    double update(double y, double x) {
        const double t = previous();
        q += x*x;
        c += y*x;
        m = std::max(m,std::max(sq(y),sq(y-x)));
        return t;
    }
};

struct Gate {
    const double a;
    double q=0, u=0;
    const Vec &r, &logw;
    double radius() const {
        if (a==0.) return 0.;
        const double b=2*a, logu=std::log1p(u);
        double best=INFINITY;
        for (std::size_t j=0; j<r.size(); ++j) {
            best=std::min(best,b*(1+r[j])*(logw[j]+logu)+q/(2*b*r[j]));
        }
        return best;
    }
    void update(double yy, double xx) {
        if (a>0) u+=.5*(yy+.25*xx)/sq(a);
        q+=xx;
    }
};

struct Sum {
    Vec s;
    double norm2=0;
    int rejected=0;
    explicit Sum(int m):s(m) {}
    void take(const Vec &d, double radius) {
        if (norm2>sq(radius)) { ++rejected; return; }
        norm2=0.;
        for (std::size_t j=0; j<s.size(); ++j) {
            s[j]+=d[j];
            norm2+=sq(s[j]);
        }
    }
};

enum { PAIR, UNGUARDED, MODEL, SCALAR, REFERENCE, CENTERED, TIGHT, METHODS };
}

// Inputs are weighted per-group contributions in n-times-mean units.
// Outputs are total accepted increments in score space, then diagnostics.
extern "C" int edge_scan(int n, int m, int grid, int orders,
    const double *y, const double *h, const std::int64_t *ix,
    const double *radii, const double *logw,
    double a, double reference, double tight, double *out, double *report) {
    if (n<1 || m<2 || m>512 || grid<1 || orders<1 ||
        !(a>0 && reference>0 && tight>=0)) return 1;
    try {
        const Vec r(radii,radii+grid), logs(logw,logw+grid);
        const int edges=m*(m-1)/2;
        for (int path=0; path<orders; ++path) {
            Gate gate{a,0,0,r,logs}, single{reference,0,0,r,logs}, local{tight,0,0,r,logs};
            std::vector<Fit> pair(edges), center(edges), origin(m);
            std::vector<Sum> sums(METHODS,Sum(m));
            Vec average(m,0.), d(m), c(m), x(m), plain(m), coeff(m), ref(m);
            Fit scalar;
            double discarded=0, signal=0, raw_weight=0;
            for (int step=0; step<n; ++step) {
                const auto row=ix[static_cast<std::size_t>(path)*n+step];
                if (row<0 || row>=n) return 2;
                const double *g=y+row*m, *f=h+row*m;
                const double radius=gate.radius(), baseline=single.radius(), small=local.radius();
                const double alpha=scalar.previous();
                double mean_x=0., sum_x=0., sum_y=0.;
                for (int j=0; j<m; ++j) {
                    x[j]=g[j]-f[j];
                    mean_x+=x[j]/m;
                    ref[j]=origin[j].update(g[j],x[j])*x[j];
                    sum_x+=sq(x[j]); sum_y+=sq(g[j]);
                }
                // If B_ij=(e_j-e_i)/sqrt(m), its adjoint subtracts at i
                // and adds at j. Here both square roots cancel on each edge.
                std::fill(d.begin(),d.end(),0.);
                std::fill(c.begin(),c.end(),0.);
                double yy=0., xx=0., hh=0., yx=0., unprojected=0.;
                int k=0;
                for (int i=0; i<m; ++i) {
                    for (int j=i+1; j<m; ++j,++k) {
                        const double value=g[j]-g[i], diff=x[j]-x[i];
                        const double t=pair[k].update(value,diff);
                        const double t0=center[k].update(value-(average[j]-average[i]),diff);
                        const double proposed=t*diff/m, alt=t0*diff/m;
                        d[i]-=proposed; d[j]+=proposed;
                        c[i]-=alt; c[j]+=alt;
                        yy+=sq(value); xx+=sq(diff); hh+=sq(value-diff);
                        yx+=value*diff;
                        unprojected+=sq(t*diff);
                        raw_weight+=t;
                    }
                }
                // Keep the scalar fit in the same unnormalized edge units.
                scalar.q+=xx;
                scalar.c+=yx;
                scalar.m=std::max(scalar.m,std::max(yy,hh));
                double projected=0.;
                for (int j=0; j<m; ++j) {
                    projected+=sq(d[j]);
                    plain[j]=x[j]-mean_x;
                    coeff[j]=alpha*plain[j];
                    average[j]+=(g[j]-average[j])/(step+1.);
                }
                signal+=unprojected/m;
                discarded+=unprojected/m-projected;
                sums[PAIR].take(d,radius);
                sums[UNGUARDED].take(d,INFINITY);
                sums[MODEL].take(plain,radius);
                sums[SCALAR].take(coeff,radius);
                sums[REFERENCE].take(ref,baseline);
                sums[CENTERED].take(c,radius);
                sums[TIGHT].take(d,small);
                gate.update(yy/m,xx/m);
                single.update(sum_y,sum_x);
                local.update(yy/m,xx/m);
            }
            const double fraction=signal>0 ? discarded/signal : 0.;
            for (int j=0; j<METHODS; ++j) {
                const auto &g=j==REFERENCE ? single : (j==TIGHT ? local : gate);
                const auto z=static_cast<std::size_t>(path)*METHODS+j;
                const auto &state=sums[j];
                std::copy(state.s.begin(),state.s.end(),out+z*m);
                double *v=report+z*7;
                v[0]=state.rejected;
                v[1]=std::sqrt(state.norm2);
                v[2]=g.radius()+2.*g.a;
                v[3]=g.q;
                v[4]=g.u;
                v[5]=fraction;
                v[6]=raw_weight/(static_cast<double>(n)*edges);
            }
        }
    } catch (...) { return 3; }
    return 0;
}
