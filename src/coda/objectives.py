"""Within-setting supervision and surrogate-anchored optimization."""

import torch
from torch.nn import functional as F

from .networks import density_kl


def loo(rewards):
    """Center each reference against the other draws for its own prompt and latent."""
    count = rewards.shape[-1]
    if count < 2:
        raise ValueError("LOO centering requires at least two references")
    return rewards - (rewards.sum(-1, keepdims=True) - rewards) / (count - 1)


def predict_references(surrogate, conditions, masses):
    count = masses.size(1)
    return surrogate(conditions.repeat_interleave(count, 0), masses.flatten(0, 1)).reshape(
        -1, count
    )


def surrogate_loss(predicted, targets):
    left, right = torch.triu_indices(targets.size(1), targets.size(1), 1, device=targets.device)
    sign = (targets[:, left] - targets[:, right]).sign()
    valid = sign.ne(0)
    penalties = F.softplus(-sign * (predicted[:, left] - predicted[:, right]) / 0.5)
    ranking = (penalties * valid).sum(1) / valid.sum(1).clamp_min(1)
    return ranking.mean() + 0.25 * F.huber_loss(predicted, targets)


def mixture_regret(predicted, rewards, temperature):
    weights = (predicted / temperature).softmax(-1)
    return (rewards.amax(-1) - (weights * rewards).sum(-1)).mean().item()


@torch.no_grad()
def anchors(surrogate, conditions, masses, scale, temperature):
    """Use raw utility units for the Gibbs tilt and fitted units for refinement."""
    predictions = torch.cat(
        [
            predict_references(surrogate, c, m)
            for c, m in zip(conditions.split(40), masses.split(40), strict=True)
        ]
    )
    weights = (predictions * scale / temperature).double().softmax(-1)
    anchor = (weights.unsqueeze(-1) * masses.double()).sum(1)
    std = predictions.std(1, unbiased=False)
    return conditions, anchor, predictions.mean(1), torch.where(std < 1e-6, 1.0, std)


def policy_terms(policy, surrogate, targets):
    conditions, anchor, center, std = targets
    mass = policy(conditions)
    # Freeze the surrogate parameters while preserving the gradient through mass.
    score = ((surrogate(conditions, mass)[:, 0] - center) / std).clamp(-5, 5)
    return density_kl(anchor, mass).mean(), score.mean()
