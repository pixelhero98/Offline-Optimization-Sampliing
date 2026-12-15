"""SD3.5 Medium with density quantiles in native schedule-progress coordinates."""

import torch

from ..density import sd35_schedule


class SD35:
    def __init__(self, assets):
        from diffusers import StableDiffusion3Pipeline

        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            assets["model"], torch_dtype=torch.bfloat16, local_files_only=True
        ).to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        if self.pipe.scheduler.config.shift != 3 or self.pipe.scheduler.config.use_dynamic_shifting:
            raise ValueError("Expected the SD3.5 Medium static shift of 3")
        for name in ("transformer", "vae", "text_encoder", "text_encoder_2", "text_encoder_3"):
            getattr(self.pipe, name).eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, prompt):
        pos, neg, pooled, neg_pooled = self.pipe.encode_prompt(
            prompt=prompt,
            prompt_2=None,
            prompt_3=None,
            device="cuda",
            do_classifier_free_guidance=True,
            max_sequence_length=256,
        )
        self.embeds = dict(
            prompt_embeds=pos,
            negative_prompt_embeds=neg,
            pooled_prompt_embeds=pooled,
            negative_pooled_prompt_embeds=neg_pooled,
        )
        return torch.cat([pooled.float(), pos.float().mean(1)], dim=1)[0].cpu().numpy()

    @torch.inference_mode()
    def sample(self, x0, grid):
        expected, options = sd35_schedule(grid)
        self.pipe.scheduler = type(expected).from_config(expected.config)
        calls = []

        def observe(module, args, kwargs):
            if not calls:
                torch.testing.assert_close(kwargs["hidden_states"][:1], x0, atol=0, rtol=0)
            calls.append(float(kwargs["timestep"][0]))

        hook = self.pipe.transformer.register_forward_pre_hook(observe, with_kwargs=True)
        try:
            image = self.pipe(
                **self.embeds,
                latents=x0.clone(),
                height=1024,
                width=1024,
                num_inference_steps=len(grid) - 1,
                guidance_scale=4.5,
                max_sequence_length=256,
                **options,
            ).images[0]
        finally:
            hook.remove()
        if calls != expected.timesteps.tolist() or not torch.equal(
            self.pipe.scheduler.sigmas.cpu(), expected.sigmas
        ):
            raise RuntimeError("SD3.5 time grid differs from requested schedule")
        return image, dict(
            realized_nfe=len(calls),
            backbone_forwards=len(calls),
            model_times=calls,
            sigmas=expected.sigmas.tolist(),
        )
