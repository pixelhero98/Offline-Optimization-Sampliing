"""Exercise the complete workflow on CPU with numerical generator and scorer fixtures."""

from pathlib import Path

import numpy as np
import pytest
import torch

from coda import CODAPolicy, collection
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


def test_collection_resume_fit_and_replay(tmp_path, monkeypatch):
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
    save(config, vars(Settings("sana", "euler", 4, 2, 1, 2, [17, 42], steps=5)))
    prepare(tmp_path, config, prompts)
    run = Run(tmp_path)
    assert len({r["image_id"] for r in run.records}) == 5
    collection.collect(run, assets, device="cpu")
    collection.collect(run, assets, device="cpu")
    assert runtime.calls == 48
    collection.score(run, assets)
    first = collection.train(run, "cpu")
    checkpoint = sha(run.policy_path())
    collection.train(run, "cpu")
    assert sha(run.policy_path()) == checkpoint
    replay = CODAPolicy.from_pretrained(run.policy_path())
    args = (np.ones(2304), torch.ones(1, 32, 16, 16), "euler", 4)
    np.testing.assert_array_equal(first(*args)[0], replay(*args)[0])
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
