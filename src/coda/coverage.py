"""Unconstrained expected W1 coverage in normalized solver time."""

from itertools import combinations
from math import comb

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .networks import DENSITY_BINS as B

DEFAULT_TARGETS = 2**15
DEFAULT_CANDIDATES = 2**14


def sample_grids(rng, steps, size):
    """Draw independent uniform grids, without replacement within each grid."""
    edges = np.arange(1, B, dtype=np.int16)
    draws = rng.permuted(np.broadcast_to(edges, (size, len(edges))), axis=1)
    return np.sort(draws[:, : steps - 1], axis=1)


def _lengths(knots):
    return np.diff(knots, axis=-1, prepend=0, append=B)


def _population(steps):
    return np.array(list(combinations(range(1, B), steps - 1)), dtype=np.int16)


def _candidates(rng, steps, count):
    """Uniformly sample distinct grids, reserving exact uniform as a separate reference."""

    def nonuniform(grids):
        return grids[(_lengths(grids) * steps != B).any(axis=1)]

    # Enumerate small spaces instead of repeatedly drawing the last few missing grids.
    if comb(B - 1, steps - 1) <= 2 * count:
        grids = nonuniform(_population(steps))
        return rng.permutation(grids)[:count]

    pool = np.empty((0, steps - 1), dtype=np.int16)
    while len(pool) < count:
        draws = sample_grids(rng, steps, max(128, 2 * (count - len(pool))))
        pool = np.vstack((pool, nonuniform(draws)))
        # Keep first occurrence order to avoid a lexicographic bias.
        first = np.unique(pool, axis=0, return_index=True)[1]
        pool = pool[np.sort(first)]
    return pool[:count]


def linear_area(left, right):
    """Integral of the absolute linear interpolant on a unit interval."""
    a, b = np.abs(left), np.abs(right)
    correction = a * b / np.maximum(a + b, 1e-30)
    return (a + b) / 2 - np.where(left * right < 0, correction, 0)


def wasserstein(a, b):
    """Exact W1 from interior quantile knots in bin units, including fractional uniform."""
    delta = np.asarray(a, dtype=float) - b
    endpoints = np.zeros_like(delta[..., :1])
    delta = np.concatenate((endpoints, delta, endpoints), axis=-1)
    return linear_area(delta[..., :-1], delta[..., 1:]).mean(axis=-1) / B


def _gain_function(targets, candidates):
    """Compute mean reductions for small candidate batches without a J by N matrix."""
    steps = targets.shape[1] + 1
    side = 2 * B + 1
    x = np.arange(-B, B + 1)
    areas = (linear_area(x[:, None], x[None, :]) / (B * steps)).ravel()

    def encode(knots):
        edges = np.pad(knots, ((0, 0), (1, 1)))
        left, right = edges[:, :-1], edges[:, 1:]
        # Each interval's two signed differences index one exact area in the table.
        return (left + right).astype(float), (left * side + right).T.copy()

    target_mid, q = encode(targets)
    candidate_mid, p = encode(candidates)
    q += B * (side + 1)

    def gains(ids, nearest):
        # Jensen's inequality bounds the integral below by the midpoint rule.
        lower = cdist(candidate_mid[ids], target_mid, metric="cityblock")
        rows, cols = np.nonzero(lower <= (2 * B * steps) * nearest)
        distances = np.zeros(len(rows))
        for left, right in zip(q, p[:, ids], strict=True):
            distances += areas[left[cols] - right[rows]]
        improvement = np.maximum(nearest[cols] - distances, 0)
        return np.bincount(rows, weights=improvement, minlength=len(ids)) / len(targets)

    return gains


def _greedy(targets, candidates, count):
    """Lazy greedy selection. Each previous gain bounds the gain after adding more points."""
    steps = targets.shape[1] + 1
    uniform = B * np.arange(1, steps) / steps
    nearest = wasserstein(targets, uniform)
    gain = _gain_function(targets, candidates)
    bounds = np.full(len(candidates), np.inf)
    selected = []
    for _ in range(count):
        order = np.argsort(-bounds, kind="stable")
        best = -1.0
        for start in range(0, len(order), 16):
            ids = order[start : start + 16]
            ids = ids[bounds[ids] > best]
            if not len(ids):
                break
            gains = gain(ids, nearest)
            bounds[ids] = gains
            index = gains.argmax()
            if gains[index] > best:
                best, winner = gains[index], ids[index]
        selected.append(winner)
        bounds[winner] = -np.inf
        nearest = np.minimum(nearest, wasserstein(targets, candidates[winner]))
    return np.asarray(selected)


def _balance(costs, layout, rng, forbidden=None):
    """Minimize mean within-menu coverage error by matching one column at a time."""
    rows = np.arange(len(layout))
    while True:
        changed = False
        for column in rng.permutation(layout.shape[1]):
            others = np.delete(layout, column, axis=1)
            fixed = np.minimum.reduce(costs[others], axis=1, initial=np.inf)
            choices = layout[:, column].copy()
            cost = np.array([np.minimum(row, costs[choices]).mean(1) for row in fixed])
            if forbidden is not None:
                # A reference belongs to exactly one training menu.
                owners = forbidden[choices]
                repeated = (forbidden[others][:, None, :] == owners[None, :, None]).all(2)
                cost[repeated] = np.inf
            _, assignment = linear_sum_assignment(cost)
            if cost[rows, assignment].sum() < cost.trace() - 1e-13:
                layout[:, column] = choices[assignment]
                changed = True
        if not changed:
            return layout


def design(steps, menus, count, targets, candidates, seed):
    """Return nonuniform bin masses and balanced training and validation index tables."""
    if not 2 <= steps < B:
        raise ValueError(f"MC coverage requires 2 to {B - 1} solver steps")
    if candidates < count - 1:
        raise ValueError("Too few candidates for a complete reference set")
    target_rng, candidate_rng, rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    )
    population = comb(B - 1, steps - 1)
    q = _population(steps) if population <= targets else sample_grids(target_rng, steps, targets)
    p = _candidates(candidate_rng, steps, candidates)
    # Cycle complete menus across prompts if the lattice limits the number of slots.
    menus = min(menus, len(p) // (count - 1))
    if not menus:
        raise ValueError("Too few distinct nonuniform grids for one reference set")
    size = menus * (count - 1)
    bank = p[_greedy(q, p, size)]
    lengths = _lengths(bank)
    masses = np.repeat(1.0 / (steps * lengths), lengths.ravel()).reshape(size, B)

    # Uniform is present in every menu, including when steps does not divide B.
    uniform = wasserstein(q, B * np.arange(1, steps) / steps)
    costs = np.stack([np.minimum(uniform, wasserstein(q, ref)) for ref in bank])
    train = rng.permutation(size).reshape(menus, count - 1)
    train = _balance(costs, train, rng)
    validation = train.copy()
    if menus > 1 and count > 2:
        owners = np.empty(size, dtype=int)
        owners[train] = np.arange(menus)[:, None]
        validation[:, 0] = np.roll(train[:, 0], 1)
        validation = _balance(costs, validation, rng, owners)
    return masses, rng.permutation(train), rng.permutation(validation)
