"""Frozen text, actual initial noise and integration-budget features."""

from dataclasses import dataclass

import numpy as np
from torch.nn import functional as F


@dataclass(frozen=True)
class Profile:
    text_dim: int
    latent_shape: tuple[int, ...]
    solvers: tuple[str, ...]
    video: bool = False

    @property
    def width(self):
        channels = self.latent_shape[0 if self.video else 1]
        return self.text_dim + (64 if self.video else 16) * channels + 3


PROFILES = {
    "sana": Profile(2304, (1, 32, 16, 16), ("euler",)),
    "sd15": Profile(768, (1, 4, 64, 64), ("ipndm_v",)),
    "sd35": Profile(6144, (1, 16, 128, 128), ("flowmatch_euler",)),
    "wan21": Profile(4096, (16, 13, 60, 104), ("euler", "flow_unipc"), True),
    "wan22": Profile(4096, (48, 13, 44, 80), ("flow_unipc",), True),
}


def features(backbone, text_embedding, x0, solver, nfe):
    profile = PROFILES[backbone]
    if solver not in profile.solvers or type(nfe) is not int or nfe < 1:
        raise ValueError("Invalid solver or NFE for the specified backbone")
    text = np.asarray(text_embedding, dtype=np.float32)
    if text.shape != (profile.text_dim,) or tuple(x0.shape) != profile.latent_shape:
        raise ValueError(
            f"{backbone} expects text width {profile.text_dim} and latent {profile.latent_shape}"
        )
    if profile.video:
        pooled = F.adaptive_avg_pool3d(x0[None].float(), (4, 4, 4))
    else:
        pooled = F.adaptive_avg_pool2d(x0.float(), (4, 4))
    # One solver per fit. Its one-hot feature is 1 and every step consumes one NFE.
    result = np.concatenate(
        [text, pooled.detach().cpu().numpy().ravel(), [1.0, np.log1p(nfe), np.log1p(nfe)]]
    ).astype("float32")
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite conditioning")
    return result
