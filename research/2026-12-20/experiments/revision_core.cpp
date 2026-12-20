// Conditional excess with one bounded catalogue revision per event.
// Rows sorted by increasing event label, all intervals have a common radius.
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using std::vector;
constexpr double inf = std::numeric_limits<double>::infinity();

struct Sum {
    double num=0.,den=0.;
    void add(double x,double w) { num+=x; den+=w; }
    double ratio() const { return num/den; }
    double gap(double g) const { return num-g*den; }
};
struct Offer {
    double value, label;
};
struct Piece {
    double left,value,slope;
    Offer best;
};
struct Event {
    int start,end,cell;
    double lo,hi,mass;
    vector<Piece> parts;
    Offer full;
    Event(int a,int b,int j,double l,double h,const double* r,const double* z,
          const double* w):start(a),end(b),cell(j),lo(l),hi(h),mass(0.) {
        // Follow D backwards from hi. Store slopes and suffix maximum at
        // every knot, including both ends of the revision interval.
        double f=0.,slope=0.;
        vector<std::pair<double,double>> jumps;
        for (int i=a;i<b;++i) {
            mass+=w[i];
            f+=w[i]*(std::abs(z[i]-hi)-std::abs(r[i]-hi));
            slope+=2.*w[i]*(int(z[i]<hi)-int(r[i]<hi));
            if (lo<z[i] && z[i]<hi) jumps.emplace_back(z[i],-2.*w[i]);
            if (lo<r[i] && r[i]<hi) jumps.emplace_back(r[i],2.*w[i]);
        }
        full={f,hi};
        if (lo==hi) return;
        std::sort(jumps.rbegin(),jumps.rend());
        double right=hi;
        auto visit=[&](double s) {
            if (s<right) {
                f+=slope*(s-right);
                parts.push_back({s,f,slope,full});
                if (f>full.value) full={f,s};
                right=s;
            }
        };
        for (auto p:jumps) { visit(p.first); slope+=p.second; }
        visit(lo);
    }
    Offer above(double c) const {
        if (c<=lo) return full;
        if (c>hi || parts.empty()) throw std::runtime_error("Empty revision interval");
        auto p=parts.begin();
        // Small events normally have one piece. Binary search large ones.
        if (parts.size()>6)
            p=std::lower_bound(parts.begin(),parts.end(),c,
                   [](const Piece& t,double x){ return t.left>x; });
        else
            while (p!=parts.end() && p->left>c) ++p;
        if (p==parts.end()) throw std::runtime_error("No covering piece");
        double v=p->value+p->slope*(c-p->left);
        return v>p->best.value ? Offer{v,c}:p->best;
    }
};

struct Solution {
    double value=-inf;
    int first=0,forced=0;
    double cut=-inf;
    double price=0.;
    int single=-1;
};

class Search {
    const vector<Event>& events;
    const double* sizes;
    int d;
    vector<Sum> must,tmp;
    vector<double> acc,choice;
    vector<Offer> optional;
    int suffix;

    void advance(int a,int b,double c) {
        if (suffix<b || a>b) throw std::runtime_error("Scan order");
        // Add, never subtract, to avoid cancellation in the rare tail.
        while (suffix>b) {
            const auto& e=events[--suffix];
            must[e.cell].add(e.full.value,e.mass);
        }
        optional.clear();
        for (int i=a;i<b;++i) optional.push_back(events[i].above(c));
    }

    Sum profile(int a,int b,double g) {
        tmp=must;
        for (int i=a;i<b;++i) {
            const auto& e=events[i];
            double v=optional[i-a].value;
            if (v>g*e.mass) tmp[e.cell].add(v,e.mass);
        }
        Sum f=tmp.back();
        for (int j=d-2;j>=0;--j) {
            double s=(f.gap(g)>0.) ? 1.:sizes[j]/sizes[j+1];
            choice[j+1]=s;
            f={tmp[j].num+s*f.num,tmp[j].den+s*f.den};
        }
        if (!(f.den>0.) || !std::isfinite(f.ratio()))
            throw std::runtime_error("Empty or nonfinite profile");
        return f;
    }
public:
    Search(const vector<Event>& v,const double* grid,int n):events(v),sizes(grid),d(n),
        must(d),tmp(d),acc(d,1.),choice(d,1.),suffix(int(v.size())) {}
    void test(int a,int b,double cut,Solution& best) {
        advance(a,b,cut);
        if (b==int(events.size())) {
            // No compulsory mass. Among all nonempty choices a singleton
            // with the largest conditional excess attains the supremum.
            for (int i=a;i<b;++i) {
                double f=optional[i-a].value/events[i].mass;
                if (f>best.value) best={f,a,b,cut,0.,i};
            }
            return;
        }
        double g=std::isfinite(best.value)?best.value:0.;
        for (int it=0;it<128;++it) {
            Sum f=profile(a,b,g);
            double value=f.ratio();
            // A nonpositive residual at an already attainable value
            // excludes the entire current cutoff.
            if (value>best.value) best={value,a,b,cut,g,-1};
            if (value<g && g<=best.value) return;
            if (std::abs(value-g)<=1.e-13*(1.+std::abs(value))) return;
            g=value;
        }
        throw std::runtime_error("Fractional iteration failed");
    }

    void witness(const Solution& sol,double* factor,double* label) {
        if (!std::isfinite(sol.value)) throw std::runtime_error("Undefined optimum");
        suffix=int(events.size());
        std::fill(must.begin(),must.end(),Sum{});
        int a=sol.first,b=sol.forced;
        advance(a,b,sol.cut);
        if (sol.single>=0) {
            int i=sol.single;
            factor[i]=1./events[i].mass;
            label[i]=optional[i-a].label;
            return;
        }
        Sum f=profile(a,b,sol.price);
        if (std::abs(f.ratio()-sol.value)>1.e-10)
            throw std::runtime_error("Recovered another profile");
        acc[0]=1./f.den;
        for (int j=1;j<d;++j) acc[j]=acc[j-1]*choice[j];
        for (int i=a;i<int(events.size());++i) {
            const auto& e=events[i];
            Offer v=i>=b ? e.full:optional[i-a];
            if (i>=b || v.value>sol.price*e.mass) {
                factor[i]=acc[e.cell];
                label[i]=v.label;
            }
        }
    }
};
} // namespace

extern "C" int revision_worst(int n,int m,int d,double t,double radius,int allcuts,
    const int* offset,const int* cell,const double* grid,const double* y,
    const double* w,const double* r,const double* z,
    double* factor,double* label,double* score,double* cuts) {
    if (n<1 || m<1 || m>n || d<1 || d>m || radius<0. || offset[0] || offset[m]!=n)
        return 1;
    try {
        vector<Event> ev;
        ev.reserve(m);
        for (int i=0;i<m;++i) {
            if (offset[i]>=offset[i+1] || offset[i+1]>n || cell[i]<0 || cell[i]>=d ||
                (i && y[i]<y[i-1])) return 2;
            ev.emplace_back(offset[i],offset[i+1],cell[i],y[i]-radius,y[i]+radius,r,z,w);
        }
        Search search(ev,grid,d);
        Solution result[3];
        int a=m,b=m;
        while (a && ev[a-1].hi>=t) --a;
        while (b && ev[b-1].lo>=t) --b;
        if (a==m) return 3;
        search.test(a,b,t,result[1]);
        result[2]=result[1];
        // Right limits. At c+ an event with lo==c is optional, and
        // one with hi==c cannot enter. Skip impossible upper cutoffs.
        if (allcuts) {
            int end=b;
            while (end>0) {
                double c=ev[end-1].lo;
                while (a && ev[a-1].hi>c) --a;
                while (end && ev[end-1].lo==c) --end;
                search.test(a,b,c,result[2]);
                b=end;
            }
        }
        search.test(0,0,-inf,result[0]);
        if (result[0].value>result[2].value || !allcuts) result[2]=result[0];
        std::fill(factor,factor+size_t(3)*m,0.);
        for (int k=0;k<3;++k) {
            double* v=label+size_t(k)*m;
            for (int i=0;i<m;++i) v[i]=ev[i].lo;
            search.witness(result[k],factor+size_t(k)*m,v);
            score[k]=result[k].value;
            cuts[k]=result[k].cut;
        }
    } catch (...) { return 4; }
    return 0;
}
