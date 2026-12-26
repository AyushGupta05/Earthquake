"""P65. Optimal depth for universal inversion repair with independent endpoint choices."""
from functools import lru_cache
from itertools import combinations


def bound(n):
    if n<1:
        raise ValueError("Need an occupied list")
    return n-1 if n&(n-1)==0 else n


def crossing(n):
    """Meet the original labels, rather than comparing adjacent scores."""
    if n<1:
        raise ValueError("Need an occupied list")
    row = list(range(n))
    result = []
    for q in range(n):
        layer = []
        for i in range(q%2,n-1,2):
            a,b = row[i:i+2]
            if a>=b:
                raise ArithmeticError("Repeated token meeting")
            layer.append((a,b))
            row[i:i+2] = b,a
        if layer:
            result.append(tuple(layer))
    if row!=list(reversed(range(n))):
        raise ArithmeticError("Reversal failed")
    return tuple(result)


def optimal(n):
    from experiments.gate_schedule import layers
    return layers(n,"split") if bound(n)<n else crossing(n)


def count_tight(n):
    """Count depth n-1 schedules using the triple condition, without the depth theorem.

    Each remaining relation set is transitively closed. Expose its Hasse edges
    and try removing every perfect matching, starting from the total order.
    Counts do not distinguish permutations of disjoint gates in the same layer.
    """
    if not 1<=n<=12:
        raise ValueError("Independent finite check limited to widths 1..12")

    @lru_cache(None)
    def suffix(edges):
        if not edges:
            return 1
        covers = {(i,k) for i,k in edges if not any(
            (i,j) in edges and (j,k) in edges for j in range(i+1,k))}

        def match(left,remove):
            if not left:
                return suffix(edges-remove)
            i = min(left)
            return sum(match(left-{i,j},remove|{(i,j)}) for j in left if (i,j) in covers)
        return match(set(range(n)),set())
    return suffix(frozenset(combinations(range(n),2)))


if __name__=="__main__":
    for size in range(1,13):
        print(size,bound(size),count_tight(size))
