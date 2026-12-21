// Three deadlines, score-ordered stopping sets. Rows sharing a point move together.
// A positive amount travels only upwards in the two original scores.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <vector>
#include <iterator>
#include <limits>

namespace {
using I = std::int32_t;
struct Ticket { I id; double mass; };

class Sweep {
    std::map<I,std::vector<Ticket>> unmatched;
    I* arcs;
    double* amounts;
    bool save;
    I capacity;
public:
    // Each positive int is a new rank in the support of the prefix envelope.
    // Its negative means deletion. Multiplicities are irrelevant during traceback.
    std::vector<I> log;
    long double positive=0., sent=0.;
    I size=0;

    Sweep(I* paths, double* values, bool record, I cap)
        :arcs(paths),amounts(values),save(record),capacity(cap){}
    void add(I r, I id, double amount) {
        auto& pile=unmatched[r];
        if(pile.empty()) log.push_back(r);
        pile.push_back({id,amount});
        positive+=amount;
    }

    void remove(I r, I id, double amount) {
        auto it=unmatched.lower_bound(r);
        while(amount>0. && it!=unmatched.end()) {
            auto& pile=it->second;
            Ticket& other=pile.back();
            const double sent_now=std::min(amount,other.mass);
            if(size>=capacity) throw 1;
            if(save) {
                arcs[2*size]=other.id;
                arcs[2*size+1]=id;
                amounts[size]=sent_now;
            }
            ++size;
            sent+=sent_now;
            amount-=sent_now;
            other.mass-=sent_now;
            if(other.mass==0.) pile.pop_back();
            if(pile.empty()) {
                log.push_back(-it->first);
                it=unmatched.erase(it);
            }
        }
    }

    void point(const double* loss,const I* perm,I r,I a,I b,I virtual_row) {
        // Simultaneous equal-score updates. Using arrival order would split ties.
        for(I sign : {1,-1}) {
            for(I p=a;p<b;++p) {
                const I i=perm[p];
                const double* d=loss+3*static_cast<std::size_t>(i);
                const double z=virtual_row ? d[0]-d[1] : d[1]-d[2];
                if(!std::isfinite(z)) throw 2;
                if(z*sign>0.) {
                    const I id=2*i+virtual_row;
                    if(sign==1) add(r,id,z);
                    else remove(r,id,-z);
                }
            }
        }
    }

    void trace(I blocks,I max_rank,const std::vector<std::size_t>& offsets,I* out) {
        I last=max_rank;
        for(I b=blocks;b>0;--b) {
            auto ub=unmatched.upper_bound(last);
            last=(ub==unmatched.begin() ? 0 : std::prev(ub)->first);
            out[b-1]=last;
            while(log.size()>offsets[b-1]) {
                I change=log.back();
                log.pop_back();
                if(change>0) unmatched.erase(change);
                else unmatched.try_emplace(-change);
            }
        }
    }
};
}

// r=1 is the largest three-second score, r=m+1 is the virtual bottom point.
// perm is sorted by the one-second score then by decreasing r.
extern "C" int policy(I n,I m,I blocks,const I* edge,const I* perm,const I* rank,
    const double* loss,I* cuts,double* totals,I save,I* arcs,double* amount) {
    if(n<=0 || n>std::numeric_limits<I>::max()/4 || blocks<1 || blocks>n ||
       m<1 || m>n || edge[0]!=0 || edge[blocks]!=n) return -1;
    try {
        Sweep sw(arcs,amount,save!=0,2*n);
        std::vector<std::size_t> offsets;
        offsets.reserve(blocks);
        for(I b=0;b<blocks;++b) {
            I a=edge[b],e=edge[b+1];
            if(a>=e || a<0 || e>n) return -2;
            for(I p=a;p<e;++p)
                if(perm[p]<0 || perm[p]>=n || rank[p]<1 || rank[p]>m ||
                    (p>a && rank[p]>rank[p-1])) return -3;
            offsets.push_back(sw.log.size());
            sw.point(loss,perm,m+1,a,e,1);
            while(a<e) {
                I k=a+1;
                while(k<e && rank[k]==rank[a]) ++k;
                sw.point(loss,perm,rank[a],a,k,0);
                a=k;
            }
        }
        sw.trace(blocks,m+1,offsets,cuts);
        totals[0]=static_cast<double>(sw.positive);
        totals[1]=static_cast<double>(sw.sent);
        return sw.size;
    } catch(...) { return -4; }
}
