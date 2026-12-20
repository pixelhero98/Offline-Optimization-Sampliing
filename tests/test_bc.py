"""Check selection, fallback and exact restart from an early BC checkpoint."""

import pytest
import torch
from torch import nn

from coda import training
from coda.data import Settings, read_json


def toy_policy():
    return nn.Sequential(nn.Dropout(0.3), nn.Linear(5, 64), nn.Softmax(dim=-1))


def test_bc_restart_and_resume(tmp_path, monkeypatch):
    torch.manual_seed(42)
    policy = toy_policy()
    targets = (torch.randn(3, 5), torch.randn(3, 64).softmax(-1))
    original = training.density_kl
    # Validation improves at 20, ties at 30, then deteriorates. Interrupt after
    # the first progress save so the winner must survive a process restart.
    observed = iter([2, 1, 1] + [3] * 7)

    def kl(anchor, mass):
        if torch.is_grad_enabled():
            return original(anchor, mass)
        return torch.tensor(float(next(observed)))

    monkeypatch.setattr(training, "density_kl", kl)
    initial_rng = torch.get_rng_state()
    initial = {k: v.clone() for k, v in policy.state_dict().items()}
    with pytest.raises(StopIteration):
        training.fit_bc(policy, targets, targets, 120, tmp_path / "bc")
    observed = iter([4, 5])
    best = training.fit_bc(toy_policy(), targets, targets, 120, tmp_path / "bc")
    assert best["record"] == {"step": 20, "kl": 1.0}
    assert len(read_json(tmp_path / "bc/history.json")) == 12

    # Uninterrupted reference trajectory, stopping BC at the validation winner.
    policy.load_state_dict(initial)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-4)
    torch.set_rng_state(initial_rng)
    policy.train()
    for _ in range(20):
        optimizer.zero_grad(set_to_none=True)
        original(targets[1], policy(targets[0])).mean().backward()
        optimizer.step()
    torch.testing.assert_close(best["model"], policy.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(best["optimizer"], optimizer.state_dict(), atol=0, rtol=0)
    assert torch.equal(best["rng"], torch.get_rng_state())

    def terms(net, teacher, data):
        mass = net(data[0])
        return original(data[1], mass).mean(), mass[:, 0].mean()

    monkeypatch.setattr(training, "policy_terms", terms)
    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)
        loss, score = terms(policy, None, targets)
        (loss - 0.05 * score).backward()
        optimizer.step()
    cfg = Settings("sana", "euler", 4, 1, 1, 1, [1], steps=200)
    for run in ("first", "second"):
        folder = tmp_path / run
        training.refine_policy(toy_policy(), None, targets, targets, cfg, best, folder)
        last = torch.load(folder / "200.pt", weights_only=True)
        torch.testing.assert_close(last, policy.state_dict(), atol=0, rtol=0)
        history = read_json(folder / "history.json")
        assert [r["step"] for r in history] == [20, *range(130, 201, 10)]


@pytest.mark.parametrize("eta", [0.0, 0.05])
def test_early_bc_winner_is_deployed_on_fallback(tmp_path, monkeypatch, eta):
    torch.manual_seed(9)
    net = toy_policy()
    data = (torch.randn(3, 5), torch.randn(3, 64).softmax(-1))
    cfg = Settings("sana", "euler", 4, 1, 1, 1, [1], steps=50, eta=eta)
    budget = training.bc_steps(cfg.steps, cfg.eta)
    original = training.density_kl
    values = iter([0.1, 0.2, 0.3, 0.4, 0.5])

    def kl(anchor, mass):
        if torch.is_grad_enabled():
            return original(anchor, mass)
        return torch.tensor(next(values))

    monkeypatch.setattr(training, "density_kl", kl)
    state = training.fit_bc(net, data, data, budget, tmp_path / "bc")
    assert state["record"]["step"] == 10
    assert len(read_json(tmp_path / "bc/history.json")) == budget // 10
    scores = iter([0.1, 0.2, 0.3])

    def terms(policy, teacher, targets):
        if torch.is_grad_enabled():
            return original(targets[1], policy(targets[0])).mean(), torch.tensor(0.0)
        return torch.tensor(next(scores)), torch.tensor(0.0)

    monkeypatch.setattr(training, "policy_terms", terms)
    winner, baseline = training.refine_policy(
        net, None, data, data, cfg, state, tmp_path / "policy"
    )
    assert winner == baseline and winner["step"] == 10
    torch.testing.assert_close(net.state_dict(), state["model"], atol=0, rtol=0)
