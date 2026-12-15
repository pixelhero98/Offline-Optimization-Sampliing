"""Space-filling reference allocation in one-dimensional Wasserstein distance."""

import numpy as np

from .density import decode

STRATA = (
    "uniform",
    "mild-early",
    "strong-early",
    "mild-late",
    "strong-late",
    "U-shaped",
    "mid-peaked",
    "asymmetric",
)


def focal(center, eps):
    # Integrate the analytic density over each bin, including the bin containing its peak.
    d = np.linspace(0, 1, 65) - center
    p = np.diff(np.sign(d) * np.log1p(abs(d) / eps))
    return p / p.sum()


def space_fill(candidates, count=16):
    # Exact W1: the CDF difference is linear within each common bin.
    cdf = np.pad(np.cumsum(candidates, axis=1), ((0, 0), (1, 0)))
    best = np.full(len(cdf), np.inf)
    chosen = []
    index = 0
    for _ in range(min(count, len(cdf))):
        chosen.append(candidates[index].tolist())
        d = cdf - cdf[index]
        left, right = d[:, :-1], d[:, 1:]
        a, b = abs(left), abs(right)
        area = np.where(left * right >= 0, a + b, (a * a + b * b) / np.maximum(a + b, 1e-30))
        best = np.minimum(best, area.mean(1) / 2)
        index = int(best.argmax())
    return chosen


def references():
    pool = {"uniform": [np.full(64, 1 / 64).tolist()]}
    for strength, bounds in [("mild", (0.12, 0.8)), ("strong", (0.001, 0.075))]:
        early = space_fill([focal(0, eps) for eps in np.geomspace(*bounds, 64)])
        pool[strength + "-early"] = early
        pool[strength + "-late"] = [p[::-1] for p in early]
    epsilons = np.geomspace(0.003, 0.16, 12)
    pool["U-shaped"] = space_fill(
        [(focal(0, e) + focal(1, e)) / 2 for e in np.geomspace(0.001, 0.3, 64)]
    )
    pool["mid-peaked"] = space_fill(
        [focal(c, e) for c in np.linspace(0.3, 0.7, 13) for e in epsilons]
    )
    pool["asymmetric"] = space_fill(
        [
            w * focal(c, e) + (1 - w) * focal(1 - c, e)
            for w in (0.2, 0.35, 0.65, 0.8)
            for c in (0.05, 0.15, 0.25)
            for e in epsilons
        ]
    )
    return pool


def reference_group(pool, indices, nfe):
    masses = np.array([pool[name][indices[name]] for name in STRATA])
    grids = [np.asarray(1 - decode(p, nfe), dtype=np.float32).tobytes() for p in masses]
    if len(set(grids)) != len(STRATA):
        raise ValueError("Reference grids collide at this budget")
    return masses
