"""Native text, dimension-matched pooling of the starting latent and solver metadata."""

from dataclasses import dataclass
from math import prod, sqrt

import numpy as np
from torch.nn import functional as F


@dataclass(frozen=True)
class Profile:
    text_dim: int
    latent_shape: tuple[int, ...]
    solvers: tuple[str, ...]
    video: bool = False

    @property
    def pooled_shape(self):
        """Keep all channels and choose a grid close to the native text width."""
        channels, *axes = self.latent_shape if self.video else self.latent_shape[1:]
        frames = min(4, axes[0]) if self.video else 1
        side = round(sqrt(self.text_dim / (channels * frames)))
        if self.video:
            return channels, frames, side, side
        return channels, side, side

    @property
    def noise_dim(self):
        return prod(self.pooled_shape)

    @property
    def width(self):
        return self.text_dim + self.noise_dim + len(self.solvers) + 1


PROFILES = {
    "sana": Profile(2304, (1, 32, 16, 16), ("euler",)),
    "sd15": Profile(768, (1, 4, 64, 64), ("ipndm_v",)),
    "sd35": Profile(6144, (1, 16, 128, 128), ("flowmatch_euler",)),
    "wan21": Profile(4096, (16, 13, 60, 104), ("euler", "flow_unipc"), True),
    "wan22": Profile(4096, (48, 13, 44, 80), ("flow_unipc",), True),
}


def features(backbone, text_embedding, x0, solver, nfe):
    """Extract the same unstandardized vector for collection and deployment."""
    profile = PROFILES[backbone]
    if solver not in profile.solvers or type(nfe) is not int or nfe < 1:
        raise ValueError("Invalid solver or NFE for the specified backbone")
    text = np.asarray(text_embedding, dtype=np.float32)
    if text.shape != (profile.text_dim,) or tuple(x0.shape) != profile.latent_shape:
        raise ValueError(
            f"{backbone} expects text width {profile.text_dim} and latent {profile.latent_shape}"
        )
    pool = F.adaptive_avg_pool3d if profile.video else F.adaptive_avg_pool2d
    latent = pool(x0.detach().float(), profile.pooled_shape[1:])
    metadata = [solver == name for name in profile.solvers] + [np.log1p(nfe)]
    result = np.concatenate((text, latent.cpu().numpy().ravel(), metadata), dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite conditioning")
    return result
