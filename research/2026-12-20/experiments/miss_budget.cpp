// P102. An empirical allowance proportional to missed outcomes at each threshold.
// Rows enter and leave once. A reset rebuilds the expiration heap for survivors.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include "expiry.hpp"
#include <vector>

namespace {
using R = long double;
using threshold_time::Position;
using Tick = std::pair<Position, int>;
struct Earlier {
    bool operator()(const Tick& a, const Tick& b) const { return a > b; }
};
struct Sum {
    R x = 0, low = 0;
    void add(R v) {
        R t = x+v;
        low += std::abs(x) >= std::abs(v) ? (x-t)+v : (v-t)+x;
        x = t;
    }
    R get() const { return x+low; }
};
struct Sample {
    R r, y, d, u, w;
    int group, location = -1;
    R sign = 0;
};

R support(const std::vector<Sum>& cost, const std::vector<R>& ratio, int mode) {
    R robust = 0, row = 0, event = 0;
    for (int j=int(cost.size())-1; j>=0; --j) {
        R a = cost[j].get();
        if (mode == 2) {
            robust = a+(robust > 0 ? robust : ratio[j]*robust);
        } else {
            row += a;
            event = a+ratio[j]*event;
        }
    }
    return mode == 2 ? robust : (mode == 0 ? row : std::max(row, event));
}
} // namespace

extern "C" int allowance_fit(int n, int m, int mode, double slope, double eps, double eta,
        const double* r, const double* u, const double* y, const double* w,
        const double* levels, const int32_t* ix, double* at, double* value, int32_t* stats) {
    if (n <= 0 || m <= 0 || m > n || mode < 0 || mode > 2) return -1;
    try {
        const R s = slope, alpha = 1-2*R(eps), budget = (1-R(eps))*eta;
        std::vector<Tick> schedule, heap;
        std::vector<std::pair<R, int>> order;
        std::vector<Sample> rows;
        std::vector<int> live;
        std::vector<Sum> cost(m);
        std::vector<R> ratio(m, 1);
        for (int j=0; j+1<m; ++j) ratio[j] = R(levels[j])/levels[j+1];
        R mass = 0;
        for (int i=0; i<n; ++i) {
            if (ix[i] < 0 || ix[i] >= m) return -2;
            R d = R(u[i])-r[i];
            if (!(d >= 0 && s*d < 1)) return -3;
            rows.push_back({r[i],y[i],d,u[i],w[i],ix[i]});
            mass += w[i];
            if (w[i] == 0 || (d == 0 && (y[i] <= r[i] || budget == 0))) continue;
            schedule.emplace_back(r[i], i);
            if (y[i] > r[i]) schedule.emplace_back(y[i], i);
        }
        std::sort(schedule.begin(), schedule.end());
        int next = 0, length = int(schedule.size()), count = 0;
        int queries = 0, trims = 0, peak = 0;
        Position base;
        R frac = 1;
        auto ending = [&](int i) -> Tick {
            const auto& a = rows[i];
            return {threshold_time::ends(a.r, a.u, a.d, base, frac, s), i};
        };
        auto remove = [&](int i) {
            auto& a = rows[i];
            cost[a.group].add(-a.sign);
            live[a.location] = live.back();
            rows[live.back()].location = a.location;
            live.pop_back();
            a.location = -1;
        };
        auto violation = [&]() {
            ++queries;
            return support(cost, ratio, mode) > 2.e-14L*mass;
        };
        Position last = -std::numeric_limits<R>::infinity();
        while (next < length || !heap.empty()) {
            Position z = next < length ? schedule[next].first : std::numeric_limits<R>::infinity();
            if (!heap.empty()) z = std::min(z, heap.front().first);
            z = std::max(z, last);
            if (!std::isfinite(z.high)) return -4;
            while (!heap.empty() && heap.front().first <= z) {
                remove(heap.front().second);
                std::pop_heap(heap.begin(), heap.end(), Earlier());
                heap.pop_back();
            }
            while (next < length && schedule[next].first <= z) {
                int i = schedule[next++].second;
                auto& a = rows[i];
                if (a.r == z) {
                    if (a.y > z) cost[a.group].add(-budget*a.w);
                    auto exit = ending(i);
                    if (a.d > 0 && exit.first > z) {
                        a.location = int(live.size());
                        live.push_back(i);
                        a.sign = a.y > z ? -alpha*a.w : a.w;
                        cost[a.group].add(a.sign);
                        heap.push_back(exit);
                        std::push_heap(heap.begin(), heap.end(), Earlier());
                    }
                } else {
                    // The old miss supplies allowance even after the move has stopped.
                    cost[a.group].add(budget*a.w);
                    if (a.location >= 0) {
                        cost[a.group].add(-a.sign);
                        a.sign = a.w;
                        cost[a.group].add(a.sign);
                    }
                }
            }
            last = z;
            peak = std::max(peak, int(live.size()));
            if (live.empty() || !violation()) continue;
            order.clear();
            for (int j: live) order.emplace_back((z-rows[j].r)/rows[j].d, j);
            std::sort(order.begin(), order.end());
            R cut = frac == 1 ? 1 : std::min(R(1), frac+s*(z-base));
            do {
                if (order.empty() || order.back().first > cut+1.e-11L) return -5;
                cut = std::min(cut, order.back().first);
                ++trims;
                while (!order.empty() && order.back().first >= cut) {
                    remove(order.back().second);
                    order.pop_back();
                }
            } while (!live.empty() && violation());
            base = z;
            frac = cut;
            if (count && at[count-1] == double(z.high)) --count;
            if (count >= n || frac < 0 || frac > 1) return -6;
            at[count] = double(z.high);
            value[count++] = double(frac);
            heap.clear();
            for (int j: live) heap.push_back(ending(j));
            std::make_heap(heap.begin(), heap.end(), Earlier());
        }
        stats[0] = queries;
        stats[1] = trims;
        stats[2] = peak;
        return count;
    } catch (...) {
        return -7;
    }
}
