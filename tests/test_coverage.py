"""Reward-independent reference generation and prompt assignments."""

from collections import Counter

import numpy as np
import pytest

from coda import coverage
from coda.data import Run, Settings, prepare, read_json, save, sha
from coda.density import decode
from coda.references import STRATA, ReferenceConfig, reference_group, references


def test_default_and_unconstrained_support():
    spec = ReferenceConfig()
    assert (spec.method, spec.targets, spec.candidates) == ("family", 2**15, 2**14)
    assert (spec.count, spec.menus) == (8, 16)
    rng = np.random.default_rng(11)
    grids = coverage._candidates(rng, 2, spec.candidates)
    assert sorted(grids[:, 0]) == [i for i in range(1, 64) if i != 32]
    assert len(coverage._candidates(rng, 3, 16384)) == 1953
    assert len(coverage._candidates(rng, 4, 50000)) == 39710


@pytest.mark.parametrize("steps", [4, 8, 12, 16])
def test_pruned_greedy_matches_exhaustive_gains(steps):
    rng = np.random.default_rng(19)
    q = coverage.sample_grids(rng, steps, 257)
    p = coverage._candidates(rng, steps, 72)
    assert len(np.unique(p, axis=0)) == 72
    assert (np.diff(p, axis=1, prepend=0, append=64) > 0).all()
    distances = coverage.wasserstein(q[None], p[:, None])
    nearest = coverage.wasserstein(q, np.arange(1, steps) * 64 / steps)
    selected = coverage._greedy(q, p, 14)
    assert len(set(selected)) == len(selected)
    for winner in selected:
        gains = np.maximum(nearest - distances, 0).mean(1)
        assert gains[winner] == pytest.approx(gains.max(), abs=1e-14)
        nearest = np.minimum(nearest, distances[winner])


@pytest.mark.parametrize("steps", [4, 8, 12, 16])
def test_references_and_held_out_combinations(steps):
    spec = ReferenceConfig(method="mc_w1", menus=4, targets=384, candidates=96, count=5)
    pool, sets = references(steps, 80, 123, spec)
    assert (pool, sets) == references(steps, 80, 123, spec)
    assert not any(row in sets["validation"] for row in sets["train"])
    for rows in sets.values():
        for name in pool:
            assert sorted(row[name] for row in rows) == (
                [0] * 4 if name == "uniform" else list(range(4))
            )
        for row in rows:
            masses = reference_group(pool, row, steps)
            assert masses.shape == (5, 64) and (masses > 0).all()
            np.testing.assert_allclose(masses.sum(1), 1)
            np.testing.assert_array_equal(decode(masses[0], steps), np.linspace(0, 1, steps + 1))
            for mass in masses[1:]:
                edges = decode(mass, steps) * 64
                np.testing.assert_allclose(edges, np.round(edges), atol=1e-5)
                lengths = np.diff(np.round(edges)).astype(int)
                np.testing.assert_allclose(np.repeat(1 / (steps * lengths), lengths), mass)


def test_reference_limits_and_small_lattice():
    with pytest.raises(ValueError, match="mc_w1"):
        references(2, 80, 11)
    config = ReferenceConfig(method="mc_w1")
    with pytest.raises(ValueError, match="candidates"):
        references(4, 80, 11, ReferenceConfig(method="mc_w1", candidates=5))
    with pytest.raises(ValueError, match="distinct"):
        references(2, 80, 11, ReferenceConfig(method="mc_w1", count=64))
    with pytest.raises(ValueError, match="solver steps"):
        references(64, 80, 11, config)
    with pytest.raises(ValueError, match="eight"):
        ReferenceConfig(count=3)
    pool, sets = references(2, 80, 11, config)
    assert len(sets["train"]) == len(sets["validation"]) == 8
    for rows in sets.values():
        for indices in rows:
            assert len(reference_group(pool, indices, 2)) == 8


def test_manifest_defaults_and_mc_opt_in(tmp_path):
    source = tmp_path / "prompts.json"
    save(source, {"annotations": [dict(image_id=i, caption=f"photo {i}") for i in range(105)]})
    config = tmp_path / "config.json"
    opts = dict(vars(Settings("sana", "euler", 4, 80, 20, 5, [3, 4])))
    save(config, dict(opts, references=dict(method="mc_w1", menus=4, targets=512, candidates=128)))
    prepare(tmp_path, config, source)
    run = Run(tmp_path)
    assert run.manifest["references"]["method"] == "mc_w1"
    for split, reps in [("train", 20), ("validation", 5)]:
        menus = Counter(tuple(r["refs"].items()) for r in run.records if r["split"] == split)
        assert list(menus.values()) == [reps] * 4
    assert all(r["refs"] == {"uniform": 0} for r, _, _ in run.groups(test=True))
    with pytest.raises(ValueError, match="separate run"):
        prepare(tmp_path, config, source, reference_method="family")

    root = tmp_path / "family"
    save(config, opts)
    prepare(root, config, source)
    path = root / "manifest.json"
    manifest = read_json(path)
    assert set(manifest["pool"]) == set(STRATA)
    assert manifest["references"] == {"method": "family"}
    assert manifest["pooled_shape"] == [32, 8, 8]
    assert all(r["refs"] == {"uniform": 0} for r, _, _ in Run(root).groups(test=True))
    original = sha(path)
    prepare(root, config, source)
    assert sha(path) == original
    with pytest.raises(ValueError, match="separate run"):
        prepare(root, config, source, reference_method="mc_w1")
