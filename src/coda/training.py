"""Two-stage offline training with validation-only checkpoint selection."""

from dataclasses import dataclass
from pathlib import Path

import torch

from .conditioning import PROFILES
from .data import Settings, atomic, read_json, save, sha
from .networks import DeterministicPolicy, ModelConfig, UtilitySurrogate
from .objectives import (
    anchors,
    loo,
    mixture_regret,
    policy_terms,
    predict_references,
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


def normalization(train):
    mean = train.conditions.mean(0)
    scale = train.conditions.std(0, unbiased=False)
    reward_scale = loo(train.rewards).std(unbiased=False).item()
    if reward_scale <= 0:
        raise ValueError("Degenerate training reward")
    return mean, torch.where(scale < 1e-6, 1.0, scale), reward_scale


def select_policy(history):
    limit = min(item["kl"] for item in history) * 1.15
    return min(
        (item for item in history if item["kl"] <= limit),
        key=lambda item: (-item["score"], item["step"]),
    )


def write_weights(path, value):
    with atomic(path) as temp:
        torch.save(value, temp)


def optimize(folder, model, steps, loss, validate, interval):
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
        if step % interval == 0 or step == steps:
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
    width = PROFILES[settings.backbone].width
    for table in (train, validation):
        table.validate(width)
    device = train.conditions.device
    binding = dict(
        manifest=manifest, evidence=evidence, device=device.type, settings=vars(settings)
    )
    protocol = folder / "protocol.json"
    if protocol.exists() and read_json(protocol) != binding:
        raise ValueError("Training evidence or settings changed on resume")
    if (folder / "selected.json").exists():
        selected = read_json(folder / "selected.json")
        for role in ("policy", "surrogate"):
            if selected[role + "_sha256"] != sha(folder / (role + ".pt")):
                raise ValueError(f"Selected {role} checkpoint changed")
        return CODAPolicy.from_pretrained(folder / "policy.pt", device)
    save(protocol, binding)
    mean, scale, reward_scale = normalization(train)
    x = (train.conditions - mean) / scale
    vx = (validation.conditions - mean) / scale
    advantages = loo(train.rewards) / reward_scale
    torch.manual_seed(settings.seed)
    config = ModelConfig(width)
    teacher = UtilitySurrogate(config).to(device)

    def teacher_loss(step):
        index = torch.randperm(len(x), device=device)[:64]
        return surrogate_loss(
            predict_references(teacher, x[index], train.masses[index]), advantages[index]
        )

    def teacher_validation(step):
        raw = predict_references(teacher, vx, validation.masses) * reward_scale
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
        dict(state=teacher.state_dict(), mean=mean, scale=scale, reward_scale=reward_scale),
    )
    save(teacher_dir / "history.json", history)

    train_targets = anchors(teacher, x, train.masses, reward_scale, chosen["temperature"])
    val_targets = anchors(teacher, vx, validation.masses, reward_scale, chosen["temperature"])
    torch.manual_seed(settings.seed + 1)
    policy = DeterministicPolicy(config).to(device)

    def coefficient(step):
        return settings.eta * max(0.0, (step - 0.6 * settings.steps) / (0.4 * settings.steps))

    def policy_loss(step):
        kl, score = policy_terms(policy, teacher, train_targets)
        return kl - coefficient(step) * score

    def policy_validation(step):
        if settings.eta > 0 and coefficient(step) == 0:
            return []
        kl, score = policy_terms(policy, teacher, val_targets)
        return [dict(step=step, kl=kl.item(), score=score.item(), coefficient=coefficient(step))]

    policy_dir = folder / "policy"
    history = optimize(policy_dir, policy, settings.steps, policy_loss, policy_validation, 10)
    selected = select_policy(history) if settings.eta else min(history, key=lambda h: h["kl"])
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
            reward_scale=reward_scale,
        ),
    )
    return replay
