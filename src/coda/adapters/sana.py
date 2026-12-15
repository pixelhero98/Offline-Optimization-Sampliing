"""SANA-600M with a custom FlowEuler grid. Adapted from GenODE."""

import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

from .images import to_image


def load_pipeline(assets):
    import app.sana_pipeline as sana_pipeline
    from transformers import AutoModelForCausalLM, AutoTokenizer

    text_snapshot = assets["sana_text"]

    def local_text_encoder(name: str, device: Any) -> tuple[Any, Any]:
        if name != "gemma-2-2b-it":
            raise ValueError(f"The pinned SANA-600M runtime refuses text encoder {name!r}.")
        tokenizer = AutoTokenizer.from_pretrained(text_snapshot, local_files_only=True)
        tokenizer.padding_side = "right"
        encoder = (
            AutoModelForCausalLM.from_pretrained(
                text_snapshot, torch_dtype=torch.bfloat16, local_files_only=True
            )
            .get_decoder()
            .to(device)
        )
        return tokenizer, encoder

    config_path = Path(assets["sana_config"])
    config = config_path.read_text()
    vae = "mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers"
    if config.count(vae) != 1:
        raise ValueError("Expected the 512px SANA configuration")
    with tempfile.TemporaryDirectory() as directory:
        resolved = Path(directory) / "sana.yaml"
        resolved.write_text(config.replace(vae, Path(assets["sana_vae"]).as_posix()))
        with patch.object(sana_pipeline, "get_tokenizer_and_text_encoder", local_text_encoder):
            pipeline = sana_pipeline.SanaPipeline(str(resolved))
    pipeline.from_pretrained(
        str(Path(assets["model"]) / "checkpoints/Sana_600M_512px_MultiLing.pth")
    )
    for module in (pipeline.model, pipeline.text_encoder, pipeline.vae):
        module.eval().requires_grad_(False)
    return pipeline


class Sana:
    def __init__(self, assets):
        from diffusion import FlowEuler

        self.pipeline = load_pipeline(assets)
        self.sampler = FlowEuler(
            self.pipeline.model, None, None, cfg_scale=4.5, flow_shift=3.0, apg=None
        )

    @torch.inference_mode()
    def encode(self, prompt):
        pipeline = self.pipeline
        from diffusion.model.utils import prepare_prompt_ar

        text = prepare_prompt_ar(prompt, pipeline.base_ratios, device=pipeline.device, show=False)[
            0
        ].strip()
        max_length = pipeline.config.text_encoder.model_max_length
        chi = pipeline.config.text_encoder.chi_prompt
        if chi:
            prefix = "\n".join(chi)
            max_length = len(pipeline.tokenizer.encode(prefix)) + max_length - 2
            text = prefix + text
        token = pipeline.tokenizer(
            [text],
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(pipeline.device)
        indices = [0] + list(range(-pipeline.config.text_encoder.model_max_length + 1, 0))
        condition = pipeline.text_encoder(token.input_ids, token.attention_mask)[0][:, None][
            :, :, indices
        ]
        condition = condition.to(pipeline.weight_dtype)
        mask = token.attention_mask[:, indices]
        uncondition = pipeline.null_caption_embs[:, None].to(pipeline.weight_dtype)
        pooled = ((condition[:, 0].float() * mask[..., None]).sum(1) / mask.sum(1, keepdim=True))[0]
        kwargs = {
            "data_info": {
                "img_hw": torch.tensor([[512.0, 512.0]], device=pipeline.device),
                "aspect_ratio": torch.tensor([[1.0]], device=pipeline.device),
            },
            "mask": mask,
        }
        self.sampler.condition, self.sampler.uncondition = condition, uncondition
        self.sampler.model_kwargs = kwargs
        return pooled.cpu().numpy()

    @torch.inference_mode()
    def sample(self, x0, grid):
        from diffusion.model.builder import vae_decode

        scheduler = self.sampler.scheduler
        nfe = len(grid) - 1
        scheduler.set_timesteps(nfe, device=x0.device)
        sigmas = torch.tensor(1 - grid, device=x0.device, dtype=torch.float32)
        scheduler.sigmas = sigmas
        scheduler.timesteps = sigmas[:-1] * scheduler.config.num_train_timesteps
        if not (sigmas.diff() < 0).all():
            raise ValueError("Collapsed SANA grid")
        calls = []
        model = self.sampler.model

        def observe(latent, *args, **kwargs):
            if not calls:
                torch.testing.assert_close(latent[:1], x0, rtol=0, atol=0)
            calls.append(1)
            return model(latent, *args, **kwargs)

        # FlowEuler normally rebuilds a shifted schedule on entry.
        with (
            patch.object(scheduler, "set_timesteps", lambda *a, **kw: None),
            patch.object(self.sampler, "model", observe),
        ):
            result = self.sampler.sample(x0.clone(), steps=nfe)
        if len(calls) != nfe or not torch.equal(sigmas, scheduler.sigmas):
            raise RuntimeError("Unexpected SANA execution grid or NFE")
        pipe = self.pipeline
        image = vae_decode(pipe.config.vae.vae_type, pipe.vae, result.to(pipe.vae_dtype))
        return to_image(image), dict(
            realized_nfe=nfe,
            backbone_forwards=len(calls),
            sigmas=sigmas.tolist(),
            model_times=scheduler.timesteps.tolist(),
        )
