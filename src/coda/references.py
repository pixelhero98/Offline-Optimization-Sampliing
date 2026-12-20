"""Shared reference designs for image and video collection."""

from dataclasses import dataclass

import numpy as np

from .coverage import DEFAULT_CANDIDATES, DEFAULT_TARGETS, design, linear_area
from .density import decode
from .networks import DENSITY_BINS

METHODS = ("family", "mc_w1")
DEFAULT_MENUS = 16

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
    d = np.linspace(0, 1, DENSITY_BINS + 1) - center
    p = np.diff(np.sign(d) * np.log1p(abs(d) / eps))
    return p / p.sum()


def space_fill(candidates, count=16):
    """Greedy farthest-point selection by exact W1 between piecewise linear CDFs."""
    cdf = np.pad(np.cumsum(candidates, axis=1), ((0, 0), (1, 0)))
    best = np.full(len(cdf), np.inf)
    chosen = []
    index = 0
    for _ in range(min(count, len(cdf))):
        chosen.append(candidates[index].tolist())
        d = cdf - cdf[index]
        best = np.minimum(best, linear_area(d[:, :-1], d[:, 1:]).mean(axis=1))
        # Mirrored profiles can tie up to floating-point roundoff.
        index = int(np.flatnonzero(best >= best.max() - 1e-14)[0])
    return chosen


def family_references():
    """Uniform and seven families of smooth, space-filling densities."""
    pool = {"uniform": [np.full(DENSITY_BINS, 1 / DENSITY_BINS).tolist()]}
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


@dataclass(frozen=True)
class ReferenceConfig:
    method: str = "family"
    targets: int = DEFAULT_TARGETS
    candidates: int = DEFAULT_CANDIDATES
    menus: int = DEFAULT_MENUS
    count: int = 8

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"Choose a reference method from {METHODS}")
        sizes = (self.targets, self.candidates, self.menus, self.count)
        if any(type(v) is not int or v < 1 for v in sizes) or self.count < 2:
            raise ValueError("Use positive integer budgets and at least two references")
        if self.method == "family" and self.count != len(STRATA):
            raise ValueError("The family method uses eight references")
        if self.method == "family" and (self.targets, self.candidates, self.menus) != (
            DEFAULT_TARGETS,
            DEFAULT_CANDIDATES,
            DEFAULT_MENUS,
        ):
            raise ValueError("Set method to mc_w1 to configure targets, candidates or menus")


def reference_names(pool):
    if set(pool) == set(STRATA):
        return STRATA
    names = ("uniform", *(f"ref-{i}" for i in range(1, len(pool))))
    if len(names) < 2 or set(pool) != set(names):
        raise ValueError("Invalid reference pool")
    return names


def references(nfe, train, seed, config=ReferenceConfig()):
    """Return a named pool and cyclic training/validation assignments."""
    if config.method == "family":
        if nfe < 3:
            raise ValueError("Family sampling needs at least three steps. Use mc_w1 for two.")
        return family_references(), None
    masses, training, validation = design(
        nfe, min(train, config.menus), config.count, config.targets, config.candidates, seed
    )
    pool = {"uniform": [np.full(DENSITY_BINS, 1 / DENSITY_BINS).tolist()]}
    # A slot keeps the same column of references in both partitions.
    for i, ids in enumerate(training.T, start=1):
        pool[f"ref-{i}"] = masses[ids].tolist()
    menus = len(training)
    owners = np.empty(len(masses), dtype=int)
    owners[training] = np.arange(menus)[:, None]

    def assignments(layout):
        return [
            {"uniform": 0, **{f"ref-{i}": int(j) for i, j in enumerate(row, start=1)}}
            for row in owners[layout]
        ]

    return pool, {"train": assignments(training), "validation": assignments(validation)}


def reference_group(pool, indices, nfe):
    names = reference_names(pool)
    masses = np.array([pool[name][indices[name]] for name in names])
    grids = [np.asarray(1 - decode(p, nfe), dtype=np.float32).tobytes() for p in masses]
    if len(set(grids)) != len(names):
        raise ValueError("Reference grids collide at this budget")
    return masses
