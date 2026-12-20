"""Two-stage offline training with validation-only checkpoint selection."""

import math
from dataclasses import dataclass
from pathlib import Path

import torch

from .conditioning import PROFILES
from .data import Settings, atomic, read_json, save, sha
from .networks import DeterministicPolicy, ModelConfig, UtilitySurrogate, density_kl
from .objectives import (
    anchors,
    loo,
    mixture_regret,
    policy_terms,
    surrogate_loss,
)
from .policy import CODAPolicy


@dataclass
class Table:
    conditions: torch.Tensor
    masses: torch.Tensor
    rewards: torch.Tensor

    def validate(self, width):
        n = len(self.conditions)
        if (
            not n
            or self.conditions.shape != (n, width)
            or self.rewards.ndim != 2
            or self.masses.shape != (n, self.rewards.shape[1], 64)
            or self.rewards.shape[0] != n
        ):
            raise ValueError("Expected one condition and one reward per reference in each group")
        if not all(torch.isfinite(t).all() for t in (self.conditions, self.masses, self.rewards)):
            raise ValueError("Nonfinite fitting data")
        if (self.masses <= 0).any() or not torch.allclose(
            self.masses.sum(-1), torch.ones_like(self.rewards)
        ):
            raise ValueError("Expected positive normalized density masses")


def normalization(train, profile):
    """Fold branch balancing into the saved training scales for exact deployment replay."""
    mean = train.conditions.mean(0)
    scale = train.conditions.std(0, unbiased=False)
    reward_scale = loo(train.rewards).std(unbiased=False).item()
    if reward_scale <= 0:
        raise ValueError("Degenerate training reward")
    scale = torch.where(scale < 1e-6, 1.0, scale)
    # Divide each standardized block by sqrt(width), then restore the shared input scale.
    text, noise = profile.text_dim, profile.noise_dim
    average = (text + noise) / 2
    scale[:text] *= math.sqrt(text / average)
    scale[text : text + noise] *= math.sqrt(noise / average)
    return mean, scale, reward_scale


def select_policy(history):
    """Compare BC and subsequent checkpoints using the same validation objective."""
    if not history or history[0]["coefficient"] != 0:
        raise ValueError("Missing BC checkpoint")
    if any(not math.isfinite(row["objective"]) for row in history):
        raise ValueError("Nonfinite validation objective")
    # History is chronological. Only strict improvement replaces the incumbent.
    return max(history, key=lambda row: row["objective"])


def bc_steps(steps, eta):
    """End the KL-only phase at 60% of the policy updates."""
    return max(1, 3 * steps // 5) if eta else steps


def write_weights(path, value):
    with atomic(path) as temp:
        torch.save(value, temp)


def optimize(folder, model, steps, loss, validate, interval, *, extra_step=None):
    """Resume from the last complete update, including the matching random streams."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    device = next(model.parameters()).device
    progress = folder / "progress.pt"
    history = []
    start = 1
    if progress.exists():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        start = saved["step"] + 1
        torch.set_rng_state(saved["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
    for step in range(start, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        value = loss(step)
        if not torch.isfinite(value):
            raise ValueError(f"Nonfinite objective at step {step}")
        value.backward()
        optimizer.step()
        if step % interval == 0 or step == steps or step == extra_step:
            model.eval()
            with torch.no_grad():
                entries = validate(step)
            if entries:
                write_weights(folder / f"{step}.pt", model.state_dict())
                history.extend(entries)
        if step % 100 == 0 or step == steps:
            state = dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                history=history,
                step=step,
                rng=torch.get_rng_state(),
            )
            if device.type == "cuda":
                state["cuda_rng"] = torch.cuda.get_rng_state(device)
            write_weights(progress, state)
    return history


def restore(folder, model, selected):
    model.load_state_dict(
        torch.load(folder / f"{selected['step']}.pt", weights_only=True, map_location="cpu")
    )
    model.eval()


def fit(
    train: Table,
    validation: Table,
    settings: Settings,
    folder: Path,
    *,
    manifest: str,
    evidence: str,
):
    """Fit on complete groups. Each input table has shape [groups, references] for rewards."""
    profile = PROFILES[settings.backbone]
    device = train.conditions.device
    protocol = folder / "protocol.json"
    previous = read_json(protocol) if protocol.exists() else None
    train.validate(profile.width)
    validation.validate(profile.width)
    config = ModelConfig(profile.width)
    binding = dict(
        manifest=manifest,
        evidence=evidence,
        device=device.type,
        settings=vars(settings),
        policy_selection="validation_objective",
        policy_schedule="bc60_fixed_eta40",
    )
    if previous is not None and previous != binding:
        raise ValueError("Training evidence or settings changed on resume")
    if (folder / "selected.json").exists():
        selected = read_json(folder / "selected.json")
        for role in ("policy", "surrogate"):
            if selected[role + "_sha256"] != sha(folder / (role + ".pt")):
                raise ValueError(f"Selected {role} checkpoint changed")
        return CODAPolicy.from_pretrained(folder / "policy.pt", device)
    save(protocol, binding)
    mean, scale, reward_scale = normalization(train, profile)
    x = (train.conditions - mean).div_(scale)
    vx = (validation.conditions - mean).div_(scale)
    advantages = loo(train.rewards) / reward_scale
    torch.manual_seed(settings.seed)
    teacher = UtilitySurrogate(config).to(device)

    def teacher_loss(step):
        index = torch.randperm(len(x), device=device)[:64]
        return surrogate_loss(teacher(x[index], train.masses[index]), advantages[index])

    def teacher_validation(step):
        raw = teacher(vx, validation.masses) * reward_scale
        return [
            dict(step=step, temperature=t, regret=mixture_regret(raw, validation.rewards, t))
            for t in (0.05, 0.1, 0.5)
        ]

    teacher_dir = folder / "surrogate"
    history = optimize(teacher_dir, teacher, settings.steps, teacher_loss, teacher_validation, 20)
    chosen = min(history, key=lambda h: (h["regret"], h["temperature"] != 0.05, h["step"]))
    restore(teacher_dir, teacher, chosen)
    teacher.requires_grad_(False)
    write_weights(
        folder / "surrogate.pt",
        dict(
            state=teacher.state_dict(),
            mean=mean,
            scale=scale,
            reward_scale=reward_scale,
            backbone=settings.backbone,
            nfe=settings.nfe,
        ),
    )
    save(teacher_dir / "history.json", history)

    train_targets = anchors(teacher, x, train.masses, reward_scale, chosen["temperature"])
    val_targets = anchors(teacher, vx, validation.masses, reward_scale, chosen["temperature"])
    torch.manual_seed(settings.seed + 1)
    policy = DeterministicPolicy(config).to(device)
    bc_step = bc_steps(settings.steps, settings.eta)

    def policy_loss(step):
        if step <= bc_step:
            conditions, anchor = train_targets[:2]
            return density_kl(anchor, policy(conditions)).mean()
        kl, score = policy_terms(policy, teacher, train_targets)
        return kl - settings.eta * score

    def policy_validation(step):
        if step < bc_step:
            return []
        kl, score = policy_terms(policy, teacher, val_targets)
        # Keep BC and all refinement runs on the same scale when sweeping training eta.
        return [
            dict(
                step=step,
                kl=kl.item(),
                score=score.item(),
                coefficient=0.0 if step == bc_step else settings.eta,
                objective=settings.selection_eta * score.item() - kl.item(),
            )
        ]

    policy_dir = folder / "policy"
    history = optimize(
        policy_dir, policy, settings.steps, policy_loss, policy_validation, 10, extra_step=bc_step
    )
    selected = select_policy(history)
    restore(policy_dir, policy, selected)
    save(policy_dir / "history.json", history)
    artifact = folder / "policy.pt"
    write_weights(
        artifact,
        dict(
            state=policy.state_dict(),
            mean=mean,
            scale=scale,
            backbone=settings.backbone,
            solver=settings.solver,
            nfe=settings.nfe,
        ),
    )
    replay = CODAPolicy.from_pretrained(artifact, device)
    with torch.inference_mode():
        torch.testing.assert_close(policy(vx), replay.net(vx), atol=0, rtol=0)
    save(
        folder / "selected.json",
        dict(
            manifest=manifest,
            policy_sha256=sha(artifact),
            surrogate_sha256=sha(folder / "surrogate.pt"),
            surrogate=chosen,
            policy=selected,
            policy_schedule=binding["policy_schedule"],
            bc=history[0],
            training_eta=settings.eta,
            objective_weight=settings.selection_eta,
            gain_over_bc=selected["objective"] - history[0]["objective"],
            used_bc=selected["step"] == bc_step,
            reward_scale=reward_scale,
        ),
    )
    return replay
