"""Wan text-to-video sampling using native Flow-UniPC or variable-step Euler."""

import importlib
import math
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from ..conditioning import PROFILES
from ..density import native_sigmas


def native_sdpa(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    if q.shape[0] != 1 or window_size != (-1, -1) or dropout_p:
        raise ValueError("Wan SDPA supports single-video global attention")
    nq = q.shape[1] if q_lens is None else int(q_lens[0])
    nk = k.shape[1] if k_lens is None else int(k_lens[0])
    query = q[:, :nq].transpose(1, 2).to(dtype)
    if q_scale is not None:
        query = query * q_scale
    key, value = (x[:, :nk].transpose(1, 2).to(dtype) for x in (k, v))
    output = F.scaled_dot_product_attention(
        query, key, value, is_causal=causal, scale=softmax_scale
    )
    output = output.transpose(1, 2).to(q.dtype)
    return F.pad(output, (0, 0, 0, 0, 0, q.shape[1] - nq))


class _GroupLatent:
    """Route only the Wan generator module's single initial draw to the group's x0."""

    def __init__(self, noise, seed):
        self.noise = noise
        self.seed = seed
        self.used = False

    def __getattr__(self, name):
        return getattr(torch, name)

    def randn(self, *shape, dtype, device, generator):
        if (
            self.used
            or tuple(shape) != tuple(self.noise.shape)
            or dtype != self.noise.dtype
            or torch.device(device) != self.noise.device
            or generator.initial_seed() != self.seed
        ):
            raise RuntimeError("Unexpected native Wan latent request")
        self.used = True
        return self.noise.clone()


class Wan:
    def __init__(self, backbone, solver, assets):
        import wan
        from wan.configs import WAN_CONFIGS

        self.solver = solver
        self.size = (832, 480) if backbone == "wan21" else (1280, 704)
        self.cfg = 6.0 if backbone == "wan21" else 5.0
        if backbone == "wan21":
            self.pipe = wan.WanT2V(WAN_CONFIGS["t2v-1.3B"], assets["model"], device_id=0)
            self.generator_module = importlib.import_module("wan.text2video")
        else:
            self.pipe = wan.WanTI2V(
                WAN_CONFIGS["ti2v-5B"],
                assets["model"],
                device_id=0,
                init_on_cpu=False,
                convert_model_dtype=False,
            )
            self.generator_module = importlib.import_module("wan.textimage2video")
        for model in (self.pipe.model, self.pipe.text_encoder.model, self.pipe.vae.model):
            model.eval().requires_grad_(False)
        self.pipe.model.to("cuda")
        self.pipe.text_encoder.model.to("cuda")
        if solver == "euler":
            self.negative = self.pipe.text_encoder([self.pipe.sample_neg_prompt], self.pipe.device)
            self.seq_len = math.prod(PROFILES[backbone].latent_shape[1:]) // 4

    @torch.inference_mode()
    def encode(self, prompt):
        self.prompt = prompt
        self.context = self.pipe.text_encoder([prompt], self.pipe.device)
        return self.context[0].float().mean(0).cpu().numpy()

    @torch.inference_mode()
    def sample(self, x0, grid, seed):
        import wan.modules.model as model_module

        with patch.object(model_module, "flash_attention", native_sdpa):
            if self.solver == "euler":
                return self._euler(x0, grid)
            return self._unipc(x0, grid, seed)

    def _euler(self, x0, grid):
        nfe = len(grid) - 1
        if grid[0] != 0 or grid[-1] != 1:
            raise ValueError("Invalid Euler grid")
        sigmas = torch.as_tensor(1 - grid, device="cuda", dtype=torch.float32)
        if not bool((sigmas.diff() < 0).all()):
            raise ValueError("Collapsed sigma grid")
        latent = x0.clone()
        field_calls = 0
        forward_calls = 0

        def count(*args):
            nonlocal forward_calls
            forward_calls += 1

        hook = self.pipe.model.register_forward_pre_hook(count)
        torch.cuda.synchronize()
        started = time.perf_counter()
        try:
            with torch.autocast("cuda", dtype=self.pipe.param_dtype):
                for index in range(nfe):
                    time_input = (sigmas[index] * self.pipe.num_train_timesteps).reshape(1)
                    positive = self.pipe.model(
                        [latent], t=time_input, context=self.context, seq_len=self.seq_len
                    )[0]
                    negative = self.pipe.model(
                        [latent], t=time_input, context=self.negative, seq_len=self.seq_len
                    )[0]
                    velocity = negative + self.cfg * (positive - negative)
                    latent = latent + (sigmas[index + 1] - sigmas[index]) * velocity.float()
                    field_calls += 1
                video = self.pipe.vae.decode([latent])[0]
        finally:
            hook.remove()
        torch.cuda.synchronize()
        if (field_calls, forward_calls) != (nfe, 2 * nfe) or not torch.isfinite(video).all():
            raise RuntimeError("Wan rollout NFE or endpoint failure")
        frames = (
            ((video.float().clamp(-1, 1) + 1) * 127.5)
            .round()
            .to(torch.uint8)
            .permute(1, 2, 3, 0)
            .cpu()
            .numpy()
        )
        trace = dict(
            realized_nfe=field_calls,
            backbone_forwards=forward_calls,
            cfg_scale=self.cfg,
            sigmas=sigmas.cpu().tolist(),
            seconds=time.perf_counter() - started,
            model_times=(sigmas[:-1] * self.pipe.num_train_timesteps).cpu().tolist(),
        )
        return frames, trace

    def _unipc(self, noise, nodes, seed):
        nfe = len(nodes) - 1
        original_class = self.generator_module.FlowUniPCMultistepScheduler
        schedulers = []
        expected_sigmas = None
        uniform = np.allclose(nodes, np.linspace(0, 1, nfe + 1), rtol=0, atol=1e-14)

        class DensityScheduler(original_class):
            def set_timesteps(scheduler, num_inference_steps, device=None, **kwargs):
                nonlocal expected_sigmas
                if num_inference_steps != nfe:
                    raise ValueError("Native generator requested a different NFE")
                expected_sigmas = native_sigmas(nodes, scheduler.sigma_max, scheduler.sigma_min)
                super().set_timesteps(
                    num_inference_steps, device=device, sigmas=expected_sigmas, shift=1
                )
                scheduler.set_begin_index(0)
                scheduler.shadow = None
                if uniform:
                    scheduler.shadow = original_class.from_config(scheduler.config)
                    scheduler.shadow.set_timesteps(num_inference_steps, device=device, shift=1)
                    scheduler.shadow.set_begin_index(0)
                schedulers.append(scheduler)

            def step(scheduler, *args, **kwargs):
                result = super().step(*args, **kwargs)
                if scheduler.shadow is not None:
                    expected = scheduler.shadow.step(*args, **kwargs)
                    torch.testing.assert_close(result[0], expected[0], rtol=0, atol=0)
                return result

        forwards = 0

        def counted(model, args, kwargs):
            nonlocal forwards
            if forwards < 2:
                torch.testing.assert_close(args[0][0], noise, rtol=0, atol=0)
            if forwards == 0:
                torch.testing.assert_close(kwargs["context"][0], self.context[0], rtol=0, atol=0)
            forwards += 1

        torch.cuda.synchronize()
        started = time.perf_counter()
        native_torch = self.generator_module.torch
        latent = _GroupLatent(noise, seed)
        hook = self.pipe.model.register_forward_pre_hook(counted, with_kwargs=True)
        try:
            self.generator_module.FlowUniPCMultistepScheduler = DensityScheduler
            self.generator_module.torch = latent
            video = self.pipe.generate(
                input_prompt=self.prompt,
                size=self.size,
                frame_num=49,
                shift=1,
                sample_solver="unipc",
                sampling_steps=nfe,
                guide_scale=self.cfg,
                seed=seed,
                offload_model=False,
            )
        finally:
            self.generator_module.torch = native_torch
            self.generator_module.FlowUniPCMultistepScheduler = original_class
            hook.remove()
        torch.cuda.synchronize()
        if (
            not latent.used
            or len(schedulers) != 1
            or forwards != 2 * nfe
            or not torch.isfinite(video).all()
        ):
            raise RuntimeError("Native generator count or endpoint check failed")
        scheduler = schedulers[0]
        torch.testing.assert_close(
            scheduler.sigmas,
            torch.tensor(np.r_[expected_sigmas, 0], dtype=torch.float32),
            rtol=0,
            atol=0,
        )
        frames = (
            ((video.float().clamp(-1, 1) + 1) * 127.5)
            .round()
            .byte()
            .permute(1, 2, 3, 0)
            .cpu()
            .numpy()
        )
        trace = dict(
            realized_nfe=nfe,
            backbone_forwards=forwards,
            cfg_sample_equivalents=2 * nfe,
            model_times=scheduler.timesteps.cpu().tolist(),
            sigmas=scheduler.sigmas.tolist(),
            seconds=time.perf_counter() - started,
            native_generator=True,
            solver="flow_unipc",
            flow_time_density=True,
            shift=1,
            starting_latent_verified=True,
            conditioning_verified=True,
            latent_source="group_x0",
            native_uniform_step_parity=uniform,
            sigma_max=scheduler.sigma_max,
            sigma_min=scheduler.sigma_min,
        )
        return frames, trace
