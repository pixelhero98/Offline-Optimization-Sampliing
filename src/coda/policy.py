"""Deterministic deployment without a utility model or reward calls."""

import torch

from .conditioning import PROFILES, features
from .density import decode, sd35_schedule
from .networks import DeterministicPolicy, ModelConfig


class CODAPolicy:
    def __init__(self, net, mean, scale, backbone, solver):
        self.net = net.eval()
        self.mean, self.scale = mean, scale
        self.backbone, self.solver = backbone, solver

    @classmethod
    def from_pretrained(cls, path, device="cpu"):
        """Load a selected policy and its training-only feature normalization."""
        data = torch.load(path, map_location=device, weights_only=True)
        mean, scale = data["mean"], data["scale"]
        matching = [name for name, profile in PROFILES.items() if profile.width == mean.numel()]
        if len(matching) != 1 or mean.ndim != 1 or scale.shape != mean.shape:
            raise ValueError("Unrecognized policy conditioning dimensions")
        backbone = matching[0]
        solver = data.get(
            "solver", data.get("cell", {}).get("solver", PROFILES[backbone].solvers[0])
        )
        if data.get("backbone", backbone) != backbone or solver not in PROFILES[backbone].solvers:
            raise ValueError("Checkpoint metadata disagrees with conditioning")
        if not (torch.isfinite(mean).all() and torch.isfinite(scale).all() and (scale > 0).all()):
            raise ValueError("Invalid normalization")
        net = DeterministicPolicy(ModelConfig(len(mean))).to(device)
        net.load_state_dict(data["state"])
        return cls(net, mean, scale, backbone, solver)

    @torch.inference_mode()
    def allocation(self, text_embedding, x0, solver, nfe):
        """Return masses and normalized progress nodes for a runtime adapter."""
        if solver != self.solver:
            raise ValueError(f"Expected solver {self.solver}")
        raw = features(self.backbone, text_embedding, x0, solver, nfe)
        condition = (torch.from_numpy(raw).to(self.mean) - self.mean) / self.scale
        mass = self.net(condition[None])[0].cpu().numpy()
        return mass, decode(mass, nfe)

    def __call__(self, text_embedding, x0, solver, nfe):
        """Return masses and grid. SD3.5 uses native model times, other profiles use progress."""
        mass, grid = self.allocation(text_embedding, x0, solver, nfe)
        if self.backbone == "sd35":
            scheduler, _ = sd35_schedule(grid)
            grid = (scheduler.sigmas * scheduler.config.num_train_timesteps).numpy()
        return mass, grid
