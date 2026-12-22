// P263. Worst conditional relative absolute loss with a radial probability bound.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
using I = std::int64_t;
using Real = long double;
constexpr Real tol = 2.e-13L;

struct Line {
    Real left, right;
    Real at(Real p) const { return left+p*(right-left); }
};

struct Piece {
    I event;
    Real prob;
    bool forced;
    Line height, label;

    // Fraction of this interval below the optional inclusion cutoff.
    Real skip(Real q) const {
        if (forced) return 0;
        if (q >= height.right) return 1;
        if (q <= height.left) return 0;
        return (q-height.left)/(height.right-height.left);
    }
};

struct Knot {
    Real x, slope, value;
};

struct Point {
    Real height, label;
};

struct Profile {
    std::vector<Knot> steps;
    std::vector<Real> knots;

    void build(I start, I stop, const double *a, const double *b, const double *w,
               double center, Real weight) {
        steps.clear();
        Real value=0, slope=0;
        for (I i=start;i<stop;++i) {
            const Real u=w[i]/weight;
            steps.push_back({a[i]-center,2*u,0});
            steps.push_back({b[i]-center,-2*u,0});
            value+=u*(a[i]-b[i]);
        }
        std::sort(steps.begin(),steps.end(),[](const Knot& u,const Knot& v){return u.x<v.x;});
        Real x=steps.front().x;
        for (auto& k:steps) {
            value+=slope*(k.x-x);
            slope+=k.slope;
            x=k.x;
            k.value=value;
            k.slope=slope;
        }
    }

    Real loss(Real x) const {
        const auto it=std::upper_bound(steps.begin(),steps.end(),x,
            [](Real a,const Knot& b){return a<b.x;});
        if (it==steps.begin()) return it->value;
        const auto& k=*(it-1);
        return it==steps.end()?k.value:k.value+k.slope*(x-k.x);
    }

    static int role(int kind, Real d, Real s) {
        // -1 absent, 0 optional, 1 forced. d is the threshold minus the center.
        if (kind==0) return 1;
        if (kind==1) return s<d?-1:(-s>=d);
        return -s>=d?-1:(s<d);
    }
    static Real endpoint(int kind, Real d, Real s, int side) {
        if (kind==1 && side<0) return std::max(-s,d);
        if (kind==-1 && side>0) return std::min(s,d);
        return side*s;
    }

    void interval(I e,int kind,Real d,Real radius,std::vector<Piece>& out) const {
        const int use=role(kind,d,radius);
        if (use<0) return;
        const Real lo=endpoint(kind,d,radius,-1), hi=endpoint(kind,d,radius,1);
        Point best{loss(lo),lo};
        if (loss(hi)>best.height) best={loss(hi),hi};
        for (const auto& k:steps)
            if (lo<k.x && k.x<hi && k.value>best.height) best={k.value,k.x};
        out.push_back({e,1.,use==1,{best.height,best.height},{best.label,best.label}});
    }

    void radial(I e,int kind,Real d,Real radius,std::vector<Piece>& out) {
        knots.clear();
        knots.push_back(0);
        knots.push_back(radius);
        if (kind && std::abs(d)<radius) knots.push_back(std::abs(d));
        for (const auto& k:steps)
            if (std::abs(k.x)<radius) knots.push_back(std::abs(k.x));
        std::sort(knots.begin(),knots.end());
        Point best{-std::numeric_limits<Real>::infinity(),0};
        for (std::size_t j=1;j<knots.size();++j) {
            const Real l=knots[j-1],r=knots[j];
            if (!(l<r)) continue;
            // On this open interval the available endpoints are affine.
            // Classify by one-sided limits in case no midpoint is representable.
            const int use=kind==0?1:(kind==1?(d>=r?-1:(d<=-r)):(d<=-r?-1:(d>=r)));
            if (use<0) continue;
            std::array<Line,3> x,f;
            for (int k=0;k<2;++k) {
                x[k]={endpoint(kind,d,l,2*k-1),endpoint(kind,d,r,2*k-1)};
                f[k]={loss(x[k].left),loss(x[k].right)};
                if (f[k].left>best.height) best={f[k].left,x[k].left};
            }
            x[2]={best.label,best.label};
            f[2]={best.height,best.height};
            // The record value is the upper envelope of two rays and a constant.
            Real edges[5]={0,1};
            int n=2;
            for (int k=0;k<3;++k) for (int h=0;h<k;++h) {
                const Real u=f[k].left-f[h].left,v=f[k].right-f[h].right;
                if ((u<0 && v>0) || (u>0 && v<0)) edges[n++]=u/(u-v);
            }
            std::sort(edges,edges+n);
            for (int h=1;h<n;++h) {
                const Real a=edges[h-1],b=edges[h],mid=(a+b)/2;
                if (!(a<b)) continue;
                int k=2;
                for (int z=0;z<2;++z)
                    if (f[z].at(mid)>f[k].at(mid)) k=z;
                const Real v0=f[k].at(a),v1=f[k].at(b);
                out.push_back({e,(b-a)*(r-l)/radius,use==1,
                               {v0,std::max(v0,v1)},{x[k].at(a),x[k].at(b)}});
            }
            for (int k=0;k<2;++k)
                if (f[k].right>best.height) best={f[k].right,x[k].right};
        }
    }
};

struct Pair {
    Real total=0, mass=0;
    void add(const Pair& a,Real w) { total+=w*a.total; mass+=w*a.mass; }
};

struct Fragment {
    Real l, r, weight, prior, moment;
};

struct Law {
    std::vector<Fragment> flat, atoms;
    Real mass=0;
    void clear() { flat.clear(); atoms.clear(); mass=0; }
    void append(const Piece& p,Real q) {
        const Real start=p.skip(q);
        if (start>=1) return;
        const Real prob=p.prob*(1-start);
        const Real u=p.label.at(start),v=p.label.right;
        auto& list=u==v?atoms:flat;
        list.push_back({std::min(u,v),std::max(u,v),prob,0,0});
        mass+=prob;
    }
    static void sort(std::vector<Fragment>& a) {
        std::sort(a.begin(),a.end(),[](const Fragment& l,const Fragment& r){return l.l<r.l;});
        Real m=0,t=0;
        for (auto& z:a) {
            z.prior=m;
            z.moment=t;
            m+=z.weight;
            t+=z.weight*(z.l+z.r)/2;
        }
    }
    // Every varying witness is +s or -s on a disjoint range of radii s.
    // The uniform fragments have disjoint interiors. Atoms are stored separately.
    static Pair below(const std::vector<Fragment>& a,Real x) {
        const auto it=std::lower_bound(a.begin(),a.end(),x,
            [](const Fragment& p,Real t){return p.l<t;});
        if (it==a.begin()) return {};
        const auto& z=*(it-1);
        const Real f=x>=z.r?1:(x-z.l)/(z.r-z.l);
        return {z.moment+f*z.weight*(z.l+std::min(x,z.r))/2,z.prior+f*z.weight};
    }
    Pair query(Real x) const {
        Pair p=below(flat,x);
        p.add(below(atoms,x),1);
        const Real slope=2*p.mass-mass;
        // Common first moment cancels when subtracting two calls.
        return {slope*x-2*p.total,slope};
    }
};

int calculate(I n,I events,I groups,const I* offsets,const I* sequence,
              const double* a,const double* b,const double* w,const double* centers,
              double threshold,double radius,double gamma,int hard,int kind,double* out,
              double* grad) {
    if (n<=0 || events<=0 || groups<=0 || offsets[0]!=0 || offsets[events]!=n ||
        radius<0 || gamma<1 || kind<-1 || kind>1) return 1;
    std::vector<Piece> pieces;
    std::vector<Real> weight(events,0);
    Profile profile;
    for (I e=0;e<events;++e) {
        const I l=offsets[e],r=offsets[e+1];
        if (l<0 || r<=l || r>n || sequence[e]<0 || sequence[e]>=groups) return 1;
        for (I i=l;i<r;++i) weight[e]+=w[i];
        if (!(weight[e]>0)) return 1;
        const Real d=threshold-centers[e];
        if (Profile::role(kind,d,radius)<0) continue;
        profile.build(l,r,a,b,w,centers[e],weight[e]);
        if (radius==0 || hard) profile.interval(e,kind,d,radius,pieces);
        else profile.radial(e,kind,d,radius,pieces);
    }
    Real forced=0,possible=0;
    for (const auto& p:pieces) {
        const Real mass=p.prob*weight[p.event];
        possible+=mass;
        if (p.forced) forced+=mass;
    }
    out[2]=forced;
    out[3]=possible;
    if (!(forced>0)) return 3;

    std::vector<Pair> by(groups);
    std::vector<Real> coeff(groups,1);
    Pair chosen;
    Real q=0;
    int k=0;
    for (;k<100;++k) {
        std::fill(by.begin(),by.end(),Pair{});
        for (const auto& p:pieces) {
            const Real start=p.skip(q);
            if (start>=1) continue;
            const Real wgt=p.prob*(1-start)*weight[p.event];
            auto& g=by[sequence[p.event]];
            g.total+=wgt*(p.height.at(start)+p.height.right)/2;
            g.mass+=wgt;
        }
        chosen={};
        for (I g=0;g<groups;++g) {
            coeff[g]=(by[g].total>q*by[g].mass)?gamma:1;
            chosen.add(by[g],coeff[g]);
        }
        if (!(chosen.mass>0)) return 2;
        // The ratio of the selected law is feasible. The global residual
        // divided by forced mass brackets a possible gain over q.
        if (std::abs(chosen.total-q*chosen.mass)<=tol*forced) break;
        q=chosen.total/chosen.mass;
    }
    if (k==100) return 4;

    Law law;
    std::size_t pos=0;
    Real replay=0,amount=0;
    for (I e=0;e<events;++e) {
        law.clear();
        while (pos<pieces.size() && pieces[pos].event==e) law.append(pieces[pos++],q);
        Law::sort(law.flat);
        Law::sort(law.atoms);
        const Real mult=coeff[sequence[e]];
        amount+=law.mass*weight[e]*mult;
        for (I i=offsets[e];i<offsets[e+1];++i) {
            const Pair act=law.query(a[i]-centers[e]);
            const Pair ref=law.query(b[i]-centers[e]);
            replay+=mult*w[i]*(act.total-ref.total);
            grad[i]=mult*w[i]*act.mass/chosen.mass;
        }
    }
    const Real actual=replay/chosen.mass;
    if (std::abs(amount/chosen.mass-1)>1.e-10L ||
        std::abs(actual-chosen.total/chosen.mass)>1.e-10L) return 5;
    out[0]=actual;
    out[1]=chosen.mass;
    out[4]=pieces.size();
    out[5]=k+1;
    out[6]=std::abs(actual-chosen.total/chosen.mass);
    out[7]=std::abs(chosen.total-q*chosen.mass)/forced;
    return 0;
}
} // namespace

extern "C" int radial_score(I n,I events,I groups,const I* offsets,const I* sequence,
              const double* a,const double* b,const double* w,const double* centers,
              double threshold,double radius,double gamma,int hard,int kind,double* out,
              double* grad) {
    try {
        return calculate(n,events,groups,offsets,sequence,a,b,w,centers,threshold,radius,
                         gamma,hard,kind,out,grad);
    } catch (...) { return 6; }
}
