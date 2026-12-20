"""Exercise the complete workflow on CPU with numerical generator and scorer fixtures."""

from pathlib import Path

import numpy as np
import pytest
import torch

from coda import CODAPolicy, collection
from coda.conditioning import PROFILES, features
from coda.data import Run, Settings, prepare, read_json, save, sha
from coda.evaluation import report


class Image:
    def __init__(self, value):
        self.value = value

    def save(self, path, format):
        path.write_text(str(self.value))


class Runtime:
    calls = 0

    def encode(self, prompt):
        return np.full(2304, len(prompt), dtype="float32")

    def sample(self, noise, grid):
        self.calls += 1
        return Image(float(grid[1]) + float(noise.mean())), dict(
            realized_nfe=4, backbone_forwards=4, model_times=(1 - grid[:-1]).tolist()
        )


class Scorer:
    def measure(self, prompt, paths):
        return [
            dict(PickScore=float(path.read_text()), VQAScore=0.5, CLIPScore=21.0) for path in paths
        ]


def test_profiles():
    configs = list((Path(__file__).parents[1] / "configs").glob("*.json"))
    assert len(configs) == 10
    for path in configs:
        settings = Settings(**read_json(path))
        assert settings.train == 4 * settings.validation
        assert settings.selection_eta == 0.05


@pytest.mark.parametrize("method", ["family", "mc_w1"])
def test_collection_resume_fit_and_replay(tmp_path, monkeypatch, method):
    runtime = Runtime()
    monkeypatch.setattr(collection, "make_adapter", lambda *args: runtime)
    monkeypatch.setattr(collection, "scorer", lambda *args: Scorer())
    assets = tmp_path / "local.json"
    save(assets, {})
    prompts = tmp_path / "prompts.json"
    save(
        prompts, {"annotations": [dict(id=i, image_id=i, caption=f"prompt {i}") for i in range(6)]}
    )
    config = tmp_path / "config.json"
    settings = Settings("sana", "euler", 4, 2, 1, 2, [17, 42], steps=5)
    opts = vars(settings).copy()
    if method == "mc_w1":
        opts["references"] = dict(method=method, targets=512, candidates=128)
    save(config, opts)
    prepare(tmp_path, config, prompts)
    run = Run(tmp_path)
    assert len({r["image_id"] for r in run.records}) == 5
    collection.collect(run, assets, device="cpu")
    collection.collect(run, assets, device="cpu")
    assert runtime.calls == 48
    collection.score(run, assets)
    first = collection.train(run, "cpu")
    checkpoint = sha(run.policy_path())
    history = read_json(tmp_path / "fit/policy/history.json")
    selection = read_json(tmp_path / "fit/selected.json")
    assert [item["step"] for item in history] == [3, 5]
    assert [item["coefficient"] for item in history] == [0, 0.05]
    assert selection["bc"] == history[0]
    assert selection["used_bc"] == (history[1]["objective"] <= history[0]["objective"])
    assert selection["gain_over_bc"] >= 0
    for item in history:
        assert item["objective"] == 0.05 * item["score"] - item["kl"]
    for name in ("policy", "surrogate"):
        data = torch.load(tmp_path / "fit" / f"{name}.pt", weights_only=True)
        assert data["mean"].shape == data["scale"].shape == (PROFILES["sana"].width,)
        assert data["state"]["condition.0.weight"].shape == (128, PROFILES["sana"].width)
    assert run.manifest["references"]["method"] == method
    collection.train(run, "cpu")
    assert sha(run.policy_path()) == checkpoint
    replay = CODAPolicy.from_pretrained(run.policy_path())
    args = (np.ones(2304), torch.ones(1, 32, 16, 16), "euler", 4)
    np.testing.assert_array_equal(first(*args)[0], replay(*args)[0])
    raw = torch.from_numpy(features("sana", *args))
    standardized = (raw - replay.mean) / replay.scale
    with torch.inference_mode():
        expected = replay.net(standardized[None])[0].numpy()
    np.testing.assert_array_equal(expected, replay(*args)[0])
    with pytest.raises(ValueError):
        replay(args[0], args[1], "ipndm_v", 4)
    collection.collect(run, assets, test=True, device="cpu")
    collection.score(run, assets, test=True)
    assert runtime.calls == 56
    assert report(run)["metrics"]["VQAScore"]["difference"] == 0
    assert len((tmp_path / "observations.jsonl").read_text().splitlines()) == 56
    _, _, folder = next(run.groups())
    path = folder / "uniform.json"
    record = read_json(path)
    record["identity"]["x0_sha256"] = "different"
    save(path, record)
    with pytest.raises(ValueError, match="unpaired"):
        collection.train(run, "cpu")


def test_fit_cadence_and_replay(tmp_path, monkeypatch):
    from coda import training
    from coda.training import Table, fit

    # Inspect the actual optimization gradients independently of the logged coefficient.
    refinement_weights = []
    terms = training.policy_terms

    def track_refinement(*args):
        kl, score = terms(*args)
        if score.requires_grad:
            score.register_hook(lambda grad: refinement_weights.append(-grad.item()))
        return kl, score

    monkeypatch.setattr(training, "policy_terms", track_refinement)
    settings = Settings("sana", "euler", 4, 2, 1, 1, [7], steps=50, eta=0.2)
    torch.manual_seed(7)
    width = PROFILES["sana"].width

    def table(n):
        return Table(torch.randn(n, width), torch.randn(n, 8, 64).softmax(-1), torch.randn(n, 8))

    args = table(2), table(1), settings, tmp_path
    binding = dict(manifest="example", evidence="example")
    policy = fit(*args, **binding)
    assert refinement_weights == pytest.approx([settings.eta] * 20)
    records = read_json(tmp_path / "policy/history.json")
    bc_history = read_json(tmp_path / "bc/history.json")
    assert [r["step"] for r in bc_history] == [10, 20, 30]
    best = min(bc_history, key=lambda r: r["kl"])
    assert [r["step"] for r in records] == [best["step"], 40, 50]
    assert records[0]["kl"] == best["kl"]
    assert [r["coefficient"] for r in records] == [0, 0.2, 0.2]
    assert all(r["objective"] == 0.05 * r["score"] - r["kl"] for r in records)
    chosen = read_json(tmp_path / "selected.json")
    assert chosen["training_eta"] == 0.2
    assert chosen["objective_weight"] == 0.05
    assert chosen["policy_schedule"] == "bc60_fixed_eta40"
    assert chosen["bc_selection"] == "minimum_validation_kl"
    assert chosen["bc_budget"] == 30
    assert chosen["policy"] == max(records, key=lambda r: r["objective"])
    saved = torch.load(tmp_path / "surrogate.pt", weights_only=True)
    assert saved["nfe"] == 4
    with pytest.raises(ValueError, match="settings changed"):
        fit(*args, manifest="changed", evidence="example")
    replay = fit(*args, **binding)
    inputs = (np.zeros(2304), torch.randn(1, 32, 16, 16), "euler", 4)
    for a, b in zip(policy(*inputs), replay(*inputs), strict=True):
        np.testing.assert_array_equal(a, b)


def test_fixed_validation_weight_across_refinement_strengths(tmp_path, monkeypatch):
    from coda import training

    # Hold observed validation terms fixed. A weight above 0.1 would favor refinement.
    original = training.policy_terms

    def terms(*args):
        if torch.is_grad_enabled():
            return original(*args)
        kl, score = next(validation)
        return torch.tensor(kl), torch.tensor(score)

    monkeypatch.setattr(training, "policy_terms", terms)
    torch.manual_seed(7)
    width = PROFILES["sana"].width
    data = training.Table(
        torch.randn(3, width), torch.randn(3, 8, 64).softmax(-1), torch.randn(3, 8)
    )
    val = training.Table(
        torch.randn(1, width), torch.randn(1, 8, 64).softmax(-1), torch.randn(1, 8)
    )
    for i, (eta, options, expected_step) in enumerate(
        [(0.01, {}, 3), (0.2, {}, 3), (0.2, {"selection_eta": 0.2}, 5), (0.0, {}, 5)]
    ):
        validation = iter([(0.01, 1.0), (0.11, 2.0)])
        settings = Settings("sana", "euler", 4, 3, 1, 1, [7], steps=5, eta=eta, **options)
        folder = tmp_path / str(i)
        training.fit(data, val, settings, folder, manifest="panel", evidence="offline")
        chosen = read_json(folder / "selected.json")
        weight = options.get("selection_eta", 0.05)
        assert chosen["objective_weight"] == weight
        assert chosen["bc"]["objective"] == pytest.approx(weight - 0.01)
        assert chosen["policy"]["step"] == expected_step
        assert chosen["used_bc"] == (weight == 0.05)


@pytest.mark.parametrize("weight", [-0.01, float("inf"), float("nan")])
def test_invalid_selection_weight(weight):
    with pytest.raises(ValueError, match="selection_eta"):
        Settings("sana", "euler", 4, 2, 1, 1, [7], selection_eta=weight)
