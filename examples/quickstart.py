"""Learn a schedule on a small numerical reward, entirely on CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from coda import CODAPolicy
from coda.conditioning import features
from coda.data import Settings
from coda.references import STRATA, family_references, reference_group
from coda.training import Table, fit


def main():
    torch.manual_seed(7)
    torch.set_num_threads(2)
    settings = Settings("sana", "euler", 4, 8, 2, 1, [7], steps=20)
    pool = family_references()
    samples = []
    for index in range(10):
        text = torch.randn(2304).numpy()
        noise = torch.randn(1, 32, 16, 16)
        condition = features("sana", text, noise, "euler", 4)
        ids = {name: index % len(pool[name]) for name in STRATA}
        masses = reference_group(pool, ids, 4)
        # A known reward prefers a different allocation center for each input.
        center = 0.5 + 0.2 * np.tanh(text[0] + noise[0, 0, :2, :2].mean().item())
        rewards = -np.square(masses @ ((np.arange(64) + 0.5) / 64) - center)
        samples.append((condition, masses, rewards))

    def table(rows):
        return Table(
            *(
                torch.tensor(np.array(column), dtype=torch.float32)
                for column in zip(*rows, strict=True)
            )
        )

    with TemporaryDirectory() as directory:
        output = Path(directory)
        fit(
            table(samples[:8]),
            table(samples[8:]),
            settings,
            output,
            manifest="example",
            evidence="seed-7",
        )
        policy = CODAPolicy.from_pretrained(output / "policy.pt")
        mass, grid = policy(text, noise, "euler", 4)
        print(f"{len(mass)} bins, total mass {mass.sum():.6f}")
        print("Euler nodes", grid)


if __name__ == "__main__":
    main()
