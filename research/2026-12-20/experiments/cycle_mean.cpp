// P198. Maximum mean of an alternating cycle. Inputs are two full
// symmetric tables. We keep every step of every optimal walk, and
// independently verify a dual upper bound using vertex potentials.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
using I = std::int64_t;
using F = double;
constexpr F inf = std::numeric_limits<F>::infinity();
}

extern "C" I cycle_mean(I m, const F* red, const F* blue, F a, F b,
                        I* cycle, F* potential, F* witness) {
    if (m < 1 || m > 1024) return -1;
    const I n = 2*m;
    try {
        std::vector<F> best((n+1)*n, -inf), cost(n*m);
        std::vector<I> pred((n+1)*n, -1);
        std::fill(best.begin(), best.begin()+n, 0.);
        // Row v lists costs entering it, with the predecessor's layer
        // implied. Each cycle alternates so every layer carries half.
        for (I v = 0; v < n; ++v) {
            const F* src = v < m ? blue : red;
            const F scale = 2.*(v < m ? b : a);
            for (I j = 0; j < m; ++j) cost[v*m+j] = scale*src[(v%m)*m+j];
        }
        for (I k = 1; k <= n; ++k) {
            for (I v = 0; v < n; ++v) {
                const I start = v < m ? m : 0;
                const F* old = &best[(k-1)*n+start];
                const F* w = &cost[v*m];
                F value = w[0]+old[0];
                I where = 0;
                for (I j = 1; j < m; ++j) {
                    const F trial = w[j]+old[j];
                    if (trial > value) {
                        value = trial;
                        where = j;
                    }
                }
                best[k*n+v] = value;
                pred[k*n+v] = start+where;
            }
        }
        F price = -inf;
        I terminal = -1;
        for (I v = 0; v < n; ++v) {
            F here = inf;
            for (I k = 0; k < n; ++k)
                here = std::min(here, (best[n*n+v]-best[k*n+v])/(n-k));
            if (here > price) {
                price = here;
                terminal = v;
            }
        }
        if (terminal < 0 || !std::isfinite(price)) return -2;
        // A dual bound for ALL cycles, regardless of how a witness is found.
        for (I v = 0; v < n; ++v) {
            F h = 0.;
            for (I k = 1; k < n; ++k) h = std::max(h, best[k*n+v]-k*price);
            potential[v] = h;
        }
        F upper = -inf;
        for (I v = 0; v < n; ++v) {
            const I start = v < m ? m : 0;
            for (I j = 0; j < m; ++j) {
                const F value = cost[v*m+j]+potential[start+j]-potential[v];
                upper = std::max(upper, value);
            }
        }
        // Trace an optimal walk of length n, retaining the predecessor
        // associated with its length. Delete the first cycle encountered.
        // Shortening the walk by d shows that this cycle's mean is at
        // least (best[n,v]-best[n-d,v])/d in exact arithmetic.
        std::vector<I> seen(n, -1), trail(n+1);
        I v = terminal;
        for (I k = 0; k <= n; ++k) {
            if (seen[v] != -1) {
                const I len = k-seen[v];
                if (len < 2 || len%2) return -3;
                F gain[2] = {0., 0.};
                for (I i = 0; i < len; ++i) {
                    const I u = trail[k-1-i];
                    const I next = (i+1 == len) ? trail[k-1] : trail[k-2-i];
                    cycle[i] = u;
                    gain[u/m] += (u < m ? red : blue)[(u%m)*m+next%m];
                }
                witness[0] = 2.*gain[0]/len;
                witness[1] = 2.*gain[1]/len;
                witness[2] = upper;
                return len;
            }
            if (k == n) return -4;
            seen[v] = k;
            trail[k] = v;
            v = pred[(n-k)*n+v];
        }
        return -5;
    } catch (...) {
        return -6;
    }
}
