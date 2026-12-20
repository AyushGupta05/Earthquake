// Maximum closure of winning states on the ordered product (landmark, reference, i, j).
#include <algorithm>
#include <cstdint>
#include <exception>
#include <queue>
#include <vector>

using Wide = __int128;
using std::vector;

struct Edge { int to, pair; Wide left; };

struct Flow {
    vector<vector<Edge>> adj;
    vector<int> level, next;
    explicit Flow(int n) : adj(n), level(n), next(n) {}
    void add(int i, int j, Wide capacity) {
        int a = static_cast<int>(adj[i].size()), b = static_cast<int>(adj[j].size());
        adj[i].push_back({j,b,capacity});
        adj[j].push_back({i,a,0});
    }
    bool bfs(int src, int sink) {
        std::fill(level.begin(),level.end(),-1);
        std::queue<int> q;
        q.push(src);
        level[src] = 0;
        while (!q.empty()) {
            int u=q.front(); q.pop();
            for (const Edge& e:adj[u]) {
                if(e.left<=0 || level[e.to]>=0) continue;
                level[e.to]=level[u]+1;
                q.push(e.to);
            }
        }
        return level[sink]>=0;
    }
    Wide path(int u, int sink, Wide f) {
        if (u==sink) return f;
        for(int& k=next[u]; k<static_cast<int>(adj[u].size()); ++k) {
            Edge& e=adj[u][k];
            if(e.left<=0 || level[e.to]!=level[u]+1) continue;
            Wide d=path(e.to,sink,std::min(f,e.left));
            if(d>0) {
                e.left-=d;
                adj[e.to][e.pair].left+=d;
                return d;
            }
        }
        return 0;
    }
    void solve(int src,int sink,Wide maximum) {
        while(bfs(src,sink)) {
            std::fill(next.begin(),next.end(),0);
            while (path(src,sink,maximum)>0) {}
        }
    }
    // The complement of nodes reaching sink in the residual graph is the
    // largest possible source side of an optimal cut.
    vector<uint8_t> largest(int sink) const {
        vector<uint8_t> in(adj.size(),1);
        in[sink]=0;
        std::queue<int> q;
        q.push(sink);
        while(!q.empty()) {
            int u=q.front(); q.pop();
            for(const Edge& e:adj[u])
                if(in[e.to] && adj[e.to][e.pair].left>0) {
                    in[e.to]=0;
                    q.push(e.to);
                }
        }
        return in;
    }
};

extern "C" int landmark(int m,int n,const int64_t* overall,const int64_t* high,
                        int64_t a,int64_t b,const uint8_t* lo,const uint8_t* hi,
                        uint8_t* out) {
    if (m<1 || n<1 || m>48 || n>48 || a<0 || b<0 || (a==0&&b==0)) return 1;
    const int plane=(m+1)*(n+1), size=4*plane;
    try {
        vector<int> active(size,-1);
        Wide inf=1;
        int k=0;
        vector<Wide> weight(size);
        for (int s=0;s<size;++s) {
            if (hi[s]>1 || lo[s]>hi[s]) return 2;
            out[s]=lo[s];
            if (lo[s]==hi[s]) continue;
            active[s]=k++;
            // Bounds checked again at the Python boundary. Each individual
            // product fits in signed 128 bits. Check the sum before adding.
            Wide x=static_cast<Wide>(a)*overall[s], y=static_cast<Wide>(b)*high[s];
            Wide bound=static_cast<Wide>(1)<<120;
            Wide u=x<0?-x:x, v=y<0?-y:y;
            if (u>bound-inf || v>bound-inf-u) return 3;
            inf+=u+v;
            weight[s]=x+y;
        }
        const int src=k,sink=k+1;
        Flow f(k+2);
        for (int s=0;s<size;++s) {
            int i=active[s];
            if (i<0) continue;
            Wide w=weight[s];
            if (w<0) f.add(src,i,-w);
            else if (w>0) f.add(i,sink,w);
            // Both boundary tables are feasible. A free state has no
            // nonwinning successor fixed above it and no winning fixed
            // predecessor, so only edges between free states are needed.
            auto edge=[&](int j) {
                if(active[j]>=0) f.add(i,active[j],inf);
            };
            if (s<2*plane) edge(s+2*plane);
            if ((s/plane)%2==0) edge(s+plane);
            if ((s%plane)/(n+1)<m) edge(s+n+1);
            if (s%(n+1)<n) edge(s+1);
        }
        f.solve(src,sink,inf);
        vector<uint8_t> side=f.largest(sink);
        if (!side[src]) return 4;
        for (int s=0;s<size;++s) if(active[s]>=0) out[s]=side[active[s]];
    } catch (const std::exception&) {
        return 5;
    }
    return 0;
}
