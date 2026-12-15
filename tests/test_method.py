import numpy as np
import pytest
import torch

from coda.conditioning import PROFILES, features
from coda.density import decode, native_sigmas
from coda.evaluation import paired_summary
from coda.networks import DeterministicPolicy, ModelConfig, UtilitySurrogate
from coda.objectives import anchors, loo, policy_terms, surrogate_loss
from coda.references import STRATA, reference_group, references
from coda.training import Table, normalization, select_policy


def test_space_filling_and_decoder():
    pool = references()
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


def test_per_group_centering_ties_and_normalization():
    scores = torch.tensor([[2.0, 5.0, 2.0], [25.0, 25.0, 25.0]])
    expected = torch.tensor([[-1.5, 3.0, -1.5], [0.0, 0.0, 0.0]])
    torch.testing.assert_close(loo(scores), expected)
    torch.testing.assert_close(loo(scores + 100), expected)
    assert surrogate_loss(torch.zeros_like(scores), torch.zeros_like(scores)) == 0
    data = Table(torch.tensor([[1.0, 3.0], [3.0, 3.0]]), torch.full((2, 3, 64), 1 / 64), scores)
    mean, scale, reward_scale = normalization(data)
    torch.testing.assert_close(mean, torch.tensor([2.0, 3.0]))
    torch.testing.assert_close(scale, torch.ones(2))
    assert reward_scale == pytest.approx(expected.std(unbiased=False).item())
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


def test_selection_and_paired_bootstrap():
    history = [
        dict(kl=1.0, score=0.0, step=10),
        dict(kl=1.1, score=4.0, step=20),
        dict(kl=1.2, score=8.0, step=30),
    ]
    assert select_policy(history)["step"] == 20
    result = paired_summary([[[0, 1], [2, 1]], [[0, 3], [1, 2]]])
    assert result["difference"] == 1.0
    assert result["ci95"] == [0.0, 2.0]


@pytest.mark.parametrize("backbone", list(PROFILES))
def test_native_condition_layout(backbone):
    spec = PROFILES[backbone]
    raw = features(
        backbone, np.ones(spec.text_dim), torch.full(spec.latent_shape, 2.0), spec.solvers[0], 8
    )
    assert len(raw) == spec.width
    np.testing.assert_array_equal(raw[spec.text_dim : -3], 2.0)
    np.testing.assert_allclose(raw[-3:], [1, np.log(9), np.log(9)])
