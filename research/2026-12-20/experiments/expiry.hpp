#pragma once
// P106. Relative event times for the two empirical scale sweeps.
// A forecast can differ from its limit by a single floating-point step.
// The real exit can then be strictly between two adjacent input levels.
#include <algorithm>
#include <cmath>

namespace threshold_time {
using Scalar = long double;

struct Position {
    Scalar high, low;
    Position(Scalar h = 0, Scalar l = 0) : high(h), low(l) {}
    friend bool operator<(Position a, Position b) {
        return a.high < b.high || (a.high == b.high && a.low < b.low);
    }
    friend bool operator>(Position a, Position b) { return b < a; }
    friend bool operator<=(Position a, Position b) { return !(b < a); }
    friend bool operator==(Position a, Position b) { return a.high == b.high && a.low == b.low; }
    friend Scalar operator-(Position a, Position b) {
        return (a.high-b.high)+(a.low-b.low);
    }
};

// TwoSum retains the rounding residual of the addition. The multiplication
// and division used to calculate the step remain ordinary floating point.
inline Position advance(Scalar base, Scalar step) {
    Scalar sum = base+step;
    Scalar right = sum-base;
    Scalar error = (base-(sum-right))+(step-right);
    return {sum, error};
}

inline Position ends(Scalar r, Scalar u, Scalar width, Position origin, Scalar right, Scalar slope) {
    if (right == 1) return u;
    Scalar initial = right+slope*(Position(r)-origin);
    Scalar denom = 1-slope*width;
    if (initial >= denom) return u;
    if (initial <= 0) return r;
    return std::min(Position(u), advance(r, width*(initial/denom)));
}
} // namespace threshold_time
