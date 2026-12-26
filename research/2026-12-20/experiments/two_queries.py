"""P232. Optimal sequential pair of queries starting with symmetric supports.

In global risk coordinates the first and last responses are (0,1) and
(1,0). Values here correspond to width times slope drop equal to two.
"""
from dataclasses import dataclass
from math import sqrt

from scipy.optimize import brentq

from experiments.report_grid import cell_grid, cell_error


def a(q):
    return (1.+sqrt(q))/(1.-sqrt(q))


def derivative_ratio(q):
    return sqrt((1.-q)/q)*((1.-sqrt(1.-q))/(1.-sqrt(q)))**2


def _half(x):
    if not 0. < x <= .5:
        raise ValueError("Expected a first query in (0, 1/2]")


@dataclass(frozen=True)
class Reply:
    first: float
    second: float
    value: float

    def pair(self):
        return self.first, self.second


def right_hard(x):
    """Force the right child to be difficult even if it gets the last call."""
    _half(x)
    diff = 1.-2.*x
    # The maximizer after imposing the lower constraint lies in [1/3,1/2].
    def derivative(q):
        return min(derivative_ratio(q)-x, a(q)/a(1.-q)-diff)
    q = brentq(derivative, 1./3., .5, xtol=1.e-15)
    d = (1.-x)/(a(q)+x*a(1.-q))
    return Reply(0., min(1., d*a(1.-q)), d)


def inner_scale(x, d):
    """Unique positive argmin of the mixed adversary objective, divided by d."""
    diff = 1.-2.*x
    if diff == 0.:
        return 1.
    return brentq(lambda k: 1.-(1.-x)/(k*k)-x*(d/(k*d+diff))**2, .5, 1., xtol=1.e-15)


def both_hard(x):
    """Force a large error in whichever child receives no additional call."""
    _half(x)
    diff = 1.-2.*x

    def slack(relative):
        if relative == 0.:
            return -1.
        d = relative*x
        k = inner_scale(x, d)
        return relative*(2.+k+(1.-x)/k+x*d/(d*k+diff))-1.

    d = x*brentq(slack, 0., 1., xtol=1.e-15)
    k = inner_scale(x, d)
    return Reply(d*(1.+1./k), d*(1.+d/(k*d+diff)), d)


def optimal():
    """One of the reflected minimizers and its normalized worst loss."""
    x = brentq(lambda u: right_hard(u).value-both_hard(u).value, 1./3., .35, xtol=1.e-15)
    return x, max(right_hard(x).value, both_hard(x).value)


def budgets(x, pair):
    if not 0. < x < 1.:
        raise ValueError("First evaluation must be interior")
    p, s = map(float, pair)
    cost = (1.-x)*p+x*s
    if not (0. <= p <= 1. and 0. <= s <= 1. and cost <= min(x, 1.-x)+2.e-14):
        raise ValueError("First reply inconsistent with symmetric endpoint policies")
    return (p, max(0., x-cost)), (max(0., 1.-x-cost), s)


def gap(u, v):
    return 0. if u+v == 0. else min(u, v)*(max(u, v)/(u+v))


def next_query(x, pair):
    """Return the next global price and worst remaining gap given the reply."""
    left, right = budgets(x, pair)
    a0, b0 = gap(*left), gap(*right)
    if a0 >= b0:
        l, r, (u, v), other = 0., x, left, b0
    else:
        l, r, (u, v), other = x, 1., right, a0
    if u == 0. or v == 0.:
        return (l+r)/2., other
    z = u/(u+v)
    q = cell_grid(1, z)
    return l+(r-l)*q[1], max(other, (u+v)*cell_error(q, z))
