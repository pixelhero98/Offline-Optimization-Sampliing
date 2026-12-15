"""CPU checks for the video-specific pairing, runtime hooks and prompt panel."""

import sys
from types import ModuleType

import numpy as np
import pytest
import torch

from coda.adapters.wan import Wan, _GroupLatent, native_sdpa
from coda.collection import validate_trace
from coda.data import Settings, select_prompts


def test_video_panel_keeps_annotations_and_split_isolation():
    settings = Settings("wan21", "flow_unipc", 8, 2, 1, 2, [3, 7])
    source = [{"prompt_en": f"clip {i}", "dimension": [f"dim{i % 2}"]} for i in range(5)]
    source.append(
        {
            "prompt_en": "  CLIP  0",
            "dimension": ["other"],
            "auxiliary_info": {"other": {"category": "indoor"}},
        }
    )
    rows = list(select_prompts(settings, source))
    assert len({r["prompt_id"] for r in rows}) == 5
    merged = next(r["vbench_info"] for r in rows if r["prompt"] == "clip 0")
    assert set(merged["dimension"]) == {"dim0", "other"}
    assert merged["auxiliary_info"]["other"]["category"] == "indoor"
    test = [r["vbench_info"] for r in rows if r["split"] == "test"]
    assert len(test) == 2
    assert {d for r in test for d in r["dimension"]} == {"dim0", "dim1", "other"}


@pytest.mark.parametrize("solver", ["euler", "flow_unipc"])
def test_attention_override_restored(monkeypatch, solver):
    wan = ModuleType("wan")
    wan.modules = ModuleType("wan.modules")
    model = wan.modules.model = ModuleType("wan.modules.model")
    original = model.flash_attention = object()
    for module in (wan, wan.modules, model):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    def sample(*args):
        assert model.flash_attention is native_sdpa
        raise RuntimeError("interrupted generation")

    adapter = Wan.__new__(Wan)
    adapter.solver = solver
    adapter._euler = adapter._unipc = sample
    with pytest.raises(RuntimeError, match="interrupted generation"):
        adapter.sample(None, None, 3)
    assert model.flash_attention is original


def test_latent_injection_and_video_nfe():
    seed = 12
    noise = torch.randn(2, 3, 4, 5)
    latent = _GroupLatent(noise, seed)
    options = dict(dtype=noise.dtype, device=noise.device, generator=torch.Generator())
    with pytest.raises(RuntimeError):
        latent.randn(*noise.shape, **options)
    options["generator"].manual_seed(seed)
    draw = latent.randn(*noise.shape, **options)
    torch.testing.assert_close(draw, noise, rtol=0, atol=0)
    assert draw.data_ptr() != noise.data_ptr()
    with pytest.raises(RuntimeError):
        latent.randn(*noise.shape, **options)
    settings = Settings("wan22", "flow_unipc", 8, 2, 1, 2, [seed])
    trace = dict(realized_nfe=8, backbone_forwards=16, model_times=np.arange(8, 0, -1))
    validate_trace(trace, settings)
    with pytest.raises(ValueError, match="forward count"):
        validate_trace(dict(trace, backbone_forwards=8), settings)
    with pytest.raises(ValueError, match="model times"):
        validate_trace(dict(trace, model_times=np.ones(8)), settings)
