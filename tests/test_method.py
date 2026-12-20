import numpy as np
import pytest
import torch

from coda.conditioning import PROFILES, features
from coda.density import decode, native_sigmas
from coda.evaluation import paired_summary
from coda.networks import DeterministicPolicy, ModelConfig, UtilitySurrogate
from coda.objectives import anchors, loo, policy_terms, surrogate_loss
from coda.references import STRATA, family_references, reference_group
from coda.training import Table, bc_steps, normalization, select_policy


def test_space_filling_and_decoder():
    pool = family_references()
    assert sum(map(len, pool.values())) == 113
    for index in range(16):
        ids = {name: index % len(pool[name]) for name in STRATA}
        for nfe in (4, 8, 12, 16):
            masses = reference_group(pool, ids, nfe)
            assert (masses > 0).all()
            np.testing.assert_allclose(masses.sum(1), 1)
            np.testing.assert_array_equal(decode(masses[0], nfe), np.linspace(0, 1, nfe + 1))
    with pytest.raises(ValueError):
        decode(np.zeros(64), 4)
    np.testing.assert_array_equal(
        native_sigmas(np.linspace(0, 1, 9), 0.999, 0), np.linspace(0.999, 0, 9)[:-1]
    )


def test_per_group_centering_and_ties():
    scores = torch.tensor([[2.0, 5.0, 2.0], [25.0, 25.0, 25.0]])
    expected = torch.tensor([[-1.5, 3.0, -1.5], [0.0, 0.0, 0.0]])
    torch.testing.assert_close(loo(scores), expected)
    torch.testing.assert_close(loo(scores + 100), expected)
    assert surrogate_loss(torch.zeros_like(scores), torch.zeros_like(scores)) == 0
    with pytest.raises(ValueError):
        loo(torch.ones(2, 1))


def test_gibbs_anchor_kl_and_frozen_gradient():
    torch.manual_seed(7)
    config = ModelConfig(4)
    teacher = UtilitySurrogate(config).eval().requires_grad_(False)
    policy = DeterministicPolicy(config).eval()
    x = torch.randn(2, 4)
    masses = torch.randn(2, 8, 64).softmax(-1)
    targets = anchors(teacher, x, masses, 1.5, 0.1)
    pred = teacher(x.repeat_interleave(8, 0), masses.flatten(0, 1)).reshape(2, 8)
    weights = (pred * 1.5 / 0.1).double().softmax(1)
    torch.testing.assert_close(targets[1], (weights[..., None] * masses.double()).sum(1))
    dist = policy(x)
    kl, score = policy_terms(policy, teacher, targets)
    direct = (targets[1] * (targets[1] / dist).log()).sum(1).mean()
    torch.testing.assert_close(kl, direct, atol=1e-6, rtol=1e-6)
    score.backward()
    assert policy.output.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in teacher.parameters())


def test_policy_selection_requires_strict_improvement_over_bc():
    assert bc_steps(2000, 0.05) == 1200
    assert bc_steps(2000, 0) == 2000
    bc = dict(coefficient=0.0, objective=-0.01, step=1200)
    first = dict(coefficient=0.05, objective=0.02, step=1210)
    late = dict(coefficient=0.05, objective=-0.02, step=2000)
    assert select_policy([bc, late]) == bc
    assert select_policy([bc, dict(late, objective=-0.01)]) == bc
    assert select_policy([bc, first, late]) == first
    assert select_policy([bc, first, dict(late, objective=0.03)])["step"] == late["step"]
    assert select_policy([bc, first, dict(late, objective=0.02)]) == first
    with pytest.raises(ValueError, match="BC"):
        select_policy([first, late])
    with pytest.raises(ValueError, match="Nonfinite"):
        select_policy([bc, dict(late, objective=float("nan"))])


def test_paired_bootstrap():
    result = paired_summary([[[0, 1], [2, 1]], [[0, 3], [1, 2]]])
    assert result["difference"] == 1.0
    assert result["ci95"] == [0.0, 2.0]


@pytest.mark.parametrize(
    ("backbone", "shape"),
    [
        ("sana", (32, 8, 8)),
        ("sd15", (4, 14, 14)),
        ("sd35", (16, 20, 20)),
        ("wan21", (16, 4, 8, 8)),
        ("wan22", (48, 4, 5, 5)),
    ],
)
def test_balanced_conditioning(backbone, shape):
    profile = PROFILES[backbone]
    assert profile.pooled_shape == shape
    text = np.random.default_rng(9).normal(size=profile.text_dim).astype(np.float32)
    noise = torch.randn(profile.latent_shape)
    solver = profile.solvers[-1]
    v = features(backbone, text, noise, solver, 8)
    assert v.shape == (profile.width,)
    pool = (
        torch.nn.functional.adaptive_avg_pool3d
        if profile.video
        else torch.nn.functional.adaptive_avg_pool2d
    )
    expected = pool(noise.reshape(1, shape[0], *noise.shape[-(len(shape) - 1) :]), shape[1:])
    a, b = profile.text_dim, profile.text_dim + profile.noise_dim
    np.testing.assert_array_equal(v[:a], text)
    np.testing.assert_allclose(v[a:b], expected.flatten().numpy(), atol=1e-6)
    np.testing.assert_array_equal(v[b:-1], [s == solver for s in profile.solvers])
    assert v[-1] == pytest.approx(np.log1p(8))
    assert np.array_equal(v, features(backbone, text, noise, solver, 8))
    assert not np.array_equal(v, features(backbone, text, -noise, solver, 8))

    # Different block widths should still contribute equal standardized energy.
    x = torch.randn(10, profile.width)
    x[:, b:] = torch.from_numpy(v[b:])
    rewards = torch.randn(10, 8)
    data = Table(x, torch.full((10, 8, 64), 1 / 64), rewards)
    mean, scale, reward_scale = normalization(data, profile)
    normalized = (x - mean) / scale
    target = (a + profile.noise_dim) / 2
    for block in (normalized[:, :a], normalized[:, a:b]):
        assert block.square().sum(1).mean().item() == pytest.approx(target, rel=1.0e-5)
    assert torch.isfinite(normalized).all()
    assert reward_scale == pytest.approx(loo(rewards).std(unbiased=False).item())


def test_features_validate_inputs():
    x0 = torch.randn(1, 32, 16, 16)
    with pytest.raises(ValueError, match="text width"):
        features("sana", np.ones(4), x0, "euler", 4)
    with pytest.raises(ValueError, match="latent"):
        features("sana", np.ones(2304), x0.flatten(), "euler", 4)
    with pytest.raises(ValueError, match="Nonfinite"):
        features("sana", np.ones(2304), x0.fill_(float("nan")), "euler", 4)
