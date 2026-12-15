"""Variable-step Adams–Bashforth updates in sigma/alpha, adapted from GenODE."""

from pathlib import Path
from types import SimpleNamespace

import torch

from .images import to_image


class SD15:
    def __init__(self, assets):
        from models.latent_diff import get_pretrained_conditioned_ldm_model

        args = SimpleNamespace(
            config=assets["ld3_config"],
            ckp_path=str(Path(assets["model"]) / "v1-5-pruned-emaonly.ckpt"),
            scale=7.5,
            low_gpu=False,
            H=512,
            W=512,
            f=8,
            C=4,
        )
        self.field, self.model, self.decoder, self.schedule, *_ = (
            get_pretrained_conditioned_ldm_model(args)
        )
        self.model.eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, prompt):
        self.positive = self.model.get_learned_conditioning([prompt])
        self.negative = self.model.get_learned_conditioning([""])
        return self.positive.float().mean(1)[0].cpu().numpy()

    @torch.inference_mode()
    def sample(self, x0, grid):
        schedule = self.schedule
        times = torch.tensor(
            schedule.T - (schedule.T - schedule.eps) * grid, device=x0.device, dtype=torch.float32
        )
        times[-1] = schedule.eps
        alpha = schedule.marginal_alpha(times.double())
        rho = schedule.marginal_std(times.double()) / alpha
        intervals = rho.diff()
        if not (torch.isfinite(rho).all() and (intervals < 0).all() and (alpha > 0).all()):
            raise ValueError("Invalid sigma/alpha integration intervals")
        latent = schedule.prior_transformation(x0.clone())
        previous = None
        evaluations = []
        for i, step in enumerate(intervals):
            current = self.field(latent, times[i].expand(1), self.positive, self.negative)
            evaluations.append(float(times[i]))
            estimate = current
            if previous is not None:
                ratio = (step / intervals[i - 1]).to(latent)
                estimate = (1 + ratio / 2) * current - (ratio / 2) * previous
            latent = (alpha[i + 1] / alpha[i]).to(latent) * latent + (alpha[i + 1] * step).to(
                latent
            ) * estimate
            previous = current
        return to_image(self.decoder(latent)), dict(
            realized_nfe=len(evaluations),
            backbone_forwards=len(evaluations),
            model_times=evaluations,
            integration_times=times.tolist(),
        )
