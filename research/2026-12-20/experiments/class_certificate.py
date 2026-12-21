"""P91. Exact rejections of finite classes for the single-distribution question."""
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.optimize import linprog


GRIDS = ((0, 1), (0, 1, 2), (0, 1, 3), (0, 1, 2, 3))


def predicted(grid, pairs):
    """The proposed classification for two inputs, stated without any LP."""
    a, b = map(set, zip(*pairs))
    whole = set(grid)
    binary = {min(grid), max(grid)}
    special = len(grid) == 2 or (len(grid) == 3 and 2*grid[1] == grid[0]+grid[2])
    if special and a <= binary and b <= binary:
        return all((min(x, u), min(y, v)) in pairs and (max(x, u), max(y, v)) in pairs
                   for (x, y), (u, v) in product(pairs, repeat=2))
    allowed = all(len(z) == 1 or z == whole or (special and z == binary) for z in (a, b))
    return (allowed and len(pairs) == len(a)*len(b)) or pairs == {(x, x) for x in grid}


def grid_bank(grid):
    if tuple(grid) not in GRIDS:
        raise ValueError("Use one of the P91 grids")
    coords = np.asarray(list(product(grid, repeat=2)), dtype=np.int64)
    bits = 1 << np.arange(len(coords), dtype=np.int64)
    masks = np.arange(1, 1 << len(coords), dtype=np.int64)
    member = ((masks[:, None] & bits[None, :]) != 0)
    keep = np.fromiter((predicted(grid, {tuple(x) for x in coords[active]}) for active in member),
                       dtype=bool, count=len(masks))
    # Row zero is unused. Other rows give the two coordinate ranges in each class.
    limits = np.zeros((len(masks)+1, 2, 2), dtype=np.int8)
    for j in range(2):
        limits[1:, j, 0] = np.where(member, coords[:, j], grid[-1]).min(axis=1)
        limits[1:, j, 1] = np.where(member, coords[:, j], grid[0]).max(axis=1)
    return coords, bits, masks, keep, limits


def weight(grid, menu):
    # Prices are stored in tenths to keep all quantities integral.
    raw = np.asarray(menu)
    if (raw.ndim != 2 or not len(raw) or raw.shape[1] != 2
            or not np.issubdtype(raw.dtype, np.integer)
            or not np.isin(raw[:, 0], grid[1:]).all() or not np.all(
                (10 <= raw[:, 1]) & (raw[:, 1] <= 200))):
        raise ValueError("Invalid price or threshold")
    return np.where(np.asarray(grid)[None, :] >= raw[:, :1], raw[:, 1:], 10).astype(np.int64)


def objectives(grid, coords, law, menu):
    mass = np.asarray(law)
    if (mass.shape != (2, len(grid)) or not np.issubdtype(mass.dtype, np.integer)
            or mass.min() < 0 or mass.max() > 10**6 or not mass.any()):
        raise ValueError("Use bounded, nonnegative, nonzero integer masses")
    abs_error = abs(coords[:, :, None] - np.asarray(grid)[None, None, :])
    total = (abs_error * mass.astype(np.int64)[None, :, :]).sum(axis=1)
    return weight(grid, menu) @ total.T


def optimal_sets(bits, masks, cost):
    """Bit mask of all risk minimizers for every class and query, including ties."""
    out = np.zeros((len(masks), len(cost)), dtype=np.int64)
    for j, row in enumerate(cost):
        for value in np.unique(row):
            group = bits[row == value].sum()
            missing = out[:, j] == 0
            out[missing, j] = masks[missing] & group
            if not np.any(out[:, j] == 0):
                break
    if not out.all():
        raise ArithmeticError("Unresolved minimum")
    return out


def inequalities(grid, menu, limits):
    """If q represents these interval answers, each row times q must be <= 0."""
    w = weight(grid, menu)
    limits = np.asarray(limits)
    if (limits.shape != (len(menu), 2) or np.any(limits[:, 0] > limits[:, 1])
            or not np.isin(limits, grid).all()):
        raise ValueError("Invalid interval answers")
    grid = np.asarray(grid)
    left = np.where(grid < limits[:, :1], w, -w)
    right = np.where(grid > limits[:, 1:], w, -w)
    return np.vstack((left, right))


def verified(A, z):
    """Check the contradiction with Python integers, independently of the solver."""
    return (len(z) == len(A) and all(type(v) is int and v >= 0 for v in z)
            and all(sum(v*int(a) for a, v in zip(column, z)) > 0 for column in A.T))


@lru_cache(maxsize=20000)
def certificate(grid, menu, pattern):
    bounds = np.asarray(pattern).reshape(-1, 2)
    if bounds[:, 0].max() <= bounds[:, 1].min():
        return None  # one atom in the intersection suffices
    A = inequalities(grid, menu, bounds)
    # Minimize the sum of the multipliers subject to A.T z >= 1.
    res = linprog(np.ones(len(A)), A_ub=-A.T, b_ub=-np.ones(len(grid)),
                  bounds=(0., None), method="highs")
    if res.status == 2:
        return None
    if not res.success:
        raise ArithmeticError(res.message)
    z = tuple(int(round(max(0., v)*10**8)) for v in res.x)
    if not verified(A, z):
        raise ArithmeticError("No strictly positive integer certificate")
    return z
