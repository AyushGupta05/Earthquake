// P77. Maximum closure on a three-dimensional product order. Costs in double precision.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {
struct Arc { int to, next; double cap; };

class Network {
    int n, src, sink;
    double eps;
    std::vector<Arc> edge;
    std::vector<int> first, level, cur, queue, route;
    std::vector<double> bottleneck;
public:
    explicit Network(int size, double tol)
        : n(size+2), src(size), sink(size+1), eps(tol),
          first(n,-1), level(n), cur(n), queue(n), route(n), bottleneck(n) {
        edge.reserve(7u*size);
    }
    void add(int from, int to, double c) {
        edge.push_back({to, first[from], c});
        first[from] = static_cast<int>(edge.size())-1;
        edge.push_back({from, first[to], 0.0});
        first[to] = static_cast<int>(edge.size())-1;
    }
    void assign(int i, double c) {
        if(c>eps) add(src,i,c);
        if(c< -eps) add(i,sink,-c);
    }
    // Returns the last residual reachability mask through level.
    void traverse(int start, bool backwards) {
        std::fill(level.begin(),level.end(),-1);
        level[start]=0;
        queue[0]=start;
        int count=1;
        for(int j=0;j<count;j++) {
            int v=queue[j];
            for(int a=first[v];a!=-1;a=edge[a].next) {
                const int next=edge[a].to;
                if(level[next]<0 && edge[a^int(backwards)].cap>eps) {
                    level[next]=level[v]+1;
                    queue[count++]=next;
                }
            }
        }
    }
    double augment() {
        int top=0, v=src;
        bottleneck[0]=std::numeric_limits<double>::infinity();
        while(v!=sink) {
            int &a=cur[v];
            while(a!=-1 && !(edge[a].cap>eps && level[edge[a].to]==level[v]+1))
                a=edge[a].next;
            if(a==-1) {
                if(top==0) return 0.;
                level[v]=-1;
                v=edge[route[--top]^1].to;
                continue;
            }
            route[top]=a;
            bottleneck[top+1]=std::min(bottleneck[top],edge[a].cap);
            ++top;
            v=edge[a].to;
        }
        const double d=bottleneck[top];
        while(top) {
            int a=route[--top];
            edge[a].cap-=d;
            edge[a^1].cap+=d;
        }
        return d;
    }
    double optimize(std::vector<char> &low,std::vector<char> &high) {
        double flow=0.;
        for(;;) {
            traverse(src,false);
            if(level[sink]<0) break;
            cur=first;
            while(double d=augment()) flow+=d;
        }
        for(int i=0;i<src;i++) low[i]=(level[i]>=0);
        traverse(sink,true);
        for(int i=0;i<src;i++) high[i]=(level[i]<0);
        return flow;
    }
};
}  // namespace

// i < j, k in (i,j]. The accepting set increases in (i-k, j-k, -k).
// Nodes beyond the observed range enter by the smallest and largest extensions.
extern "C" int field_cut(int b,int width,int size,const double* c,
                          int count,int* low,int* high,double* totals) {
    if(b<1 || b>256 || width<0 || width>b || size!=width*width*b || size>3500000
       || count!=(b+1)*(b+1) || !c || !low || !high || !totals) return 1;
    try {
        double norm=0., positive=0.;
        for(int i=0;i<size;i++) {
            norm+=std::abs(c[i]);
            positive+=std::max(0.,c[i]);
        }
        if(!std::isfinite(norm) || norm>1.e100) return 2;
        Network net(size,norm*1.e-17);
        std::vector<char> small(size),big(size);
        int n=0;
        for(int i=0;i<width;i++) for(int j=0;j<width;j++) for(int z=0;z<b;z++,n++) {
            if(i+1<width) net.add(n,n+width*b,2.*norm+1.);
            if(j+1<width) net.add(n,n+b,2.*norm+1.);
            if(z+1<b) net.add(n,n+1,2.*norm+1.);
            net.assign(n,c[n]);
        }
        const double flow=net.optimize(small,big);
        double passed_low=0.,passed_high=0.;
        for(int v=0;v<size;v++) {
            if(small[v]) passed_low+=c[v];
            if(big[v]) passed_high+=c[v];
        }
        totals[0]=positive-flow;
        totals[1]=passed_low;
        totals[2]=passed_high;
        const double tol=2.e-10*(1.+norm);
        if(std::abs(totals[0]-passed_low)>tol || std::abs(totals[0]-passed_high)>tol)
            return 3;
        std::fill(low,low+count,0);
        std::fill(high,high+count,0);
        for(int i=0;i<=b;i++) for(int j=i;j<=b;j++) {
            const int pos=i*(b+1)+j;
            int left=i, right=i;
            for(int k=i+1;k<=j;k++) {
                int x=width+i-k, y=j-k, z=b-k;
                if(x>=0 && small[(x*width+std::min(width-1,y))*b+z]) left++;
                if(y>=width || big[(std::max(x,0)*width+y)*b+z]) right++;
            }
            low[pos]=left;
            high[pos]=right;
            if(left>right) return 4;
        }
        return 0;
    } catch(...) {return 5;}
}
