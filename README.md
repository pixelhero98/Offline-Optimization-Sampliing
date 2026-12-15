# CODA

CODA learns **where to spend a fixed number of solver evaluations** when sampling a frozen image or video generator. A small deterministic policy reads a prompt embedding and the actual initial Gaussian latent. It predicts 64 positive time-bin masses. Inverse-CDF decoding turns those masses into a sampling grid for the chosen solver.

## Quick start

Use Python 3.11 or later. From the repository root, install the package in an activated virtual environment and run the CPU example.

```bash
python -m pip install .
python examples/quickstart.py
```

The [example](examples/quickstart.py) creates a numerical reward on synthetic inputs, fits both networks for 20 steps each, reloads the selected policy and prints its five Euler nodes. It needs only the core package and runs offline after installation.

## How it works

1. **Collect paired references.** For each prompt and seed, reuse one latent across eight allocations. Keep uniform and rotate seven profiles covering early, late, U-shaped, middle and asymmetric densities. Farthest-point sampling in 1-Wasserstein distance spreads out the candidates within each family.
2. **Fit a scalar surrogate.** Subtract the mean reward of the other seven references from each reward. Train a Transformer with within-group pairwise ranking and Huber regression. Select its checkpoint and Gibbs temperature by validation mixture regret.
3. **Fit the policy.** Form a Gibbs-weighted mean of the reference bin masses. Minimize forward KL from this anchor to the policy, with a refinement term differentiated through the frozen surrogate. Inference needs only the selected policy.
4. **Evaluate paired samples.** Compare CODA and uniform using identical initial noise on held-out prompts. Report paired differences and 95% bootstrap intervals by resampling whole prompts with all their seeds.

Both networks use two pre-normalized Transformer layers, width 128, four attention heads and a 256-wide feed-forward block. The supplied configurations use 2,000 steps per network. Refinement starts after 60% of policy training and reaches 0.05 at the last step. Selection maximizes the validation surrogate score among eligible checkpoints within 15% of the minimum validation KL.

## Experiments

Each [configuration](configs/) specifies one independent fit. NFE counts guided field evaluations. Wan uses two backbone forwards per evaluation.

| Generator | Solver | NFE | Offline samples | Paired test samples |
|---|---|---|---:|---:|
| SANA-600M | Euler | 4 | 1,600 | 400 |
| SD1.5 | Variable-step iPNDM | 4 | 1,600 | 400 |
| SD3.5 Medium | FlowMatch Euler | 4 | 1,600 | 400 |
| Wan2.1 T2V 1.3B | Euler | 8 | 2,400 | 400 |
| Wan2.1 T2V 1.3B | Flow-UniPC | 8, 12, 16 | 2,400 each | 400 each |
| Wan2.2 TI2V 5B in text-to-video mode | Flow-UniPC | 8, 12, 16 | 2,400 each | 400 each |

Image runs optimize **PickScore** logits and evaluate VQAScore and CLIPScore. Video runs optimize **VideoReward Overall** and evaluate the official VBench dimensions on the held-out subset. Train and validation prompts are split 80/20. The default panels use two starting latents per prompt and an additional 100 test prompts.

See [model and dataset setup](docs/workflows.md) for native code revisions, environment requirements and asset file examples. Generation and scoring require CUDA. Fitting accepts CPU or CUDA. Use a separate run directory for each configuration.

### Image workflow

Run each command in the appropriate environment. Use the same working directory and asset file for all stages.

```bash
coda prepare --config configs/sana-euler-4.json --prompts data/captions_train2014.json --run runs/sana
coda collect --run runs/sana --assets sana.local.json
coda score --run runs/sana --assets sana.local.json
coda fit --run runs/sana --device cuda
coda collect --run runs/sana --assets sana.local.json --test
coda score --run runs/sana --assets sana.local.json --test
coda report --run runs/sana
```

### Video workflow

```bash
coda prepare --config configs/wan21-flow_unipc-8.json --prompts data/VBench_full_info.json --run runs/wan
coda collect --run runs/wan --assets wan.local.json
coda score --run runs/wan --assets wan.local.json
coda fit --run runs/wan --device cuda
coda collect --run runs/wan --assets wan.local.json --test
coda score --run runs/wan --assets wan.local.json --test
coda vbench --run runs/wan
coda report --run runs/wan
```

Rerun the interrupted command to resume. Each run stores the prompt and reference assignments in `manifest.json`, the selected artifact in `fit/policy.pt`, and validation decisions in `fit/selected.json`. The final report and per-sample records are in `report.json` and `observations.jsonl`.

## Use a trained policy

```python
from coda import CODAPolicy

policy = CODAPolicy.from_pretrained("runs/sana/fit/policy.pt")
mass, grid = policy(text_embedding, x0, solver="euler", nfe=4)
```

Pass the frozen native text embedding as a one-dimensional NumPy array and the starting latent as a PyTorch tensor. Use that same tensor for sampling. The public grid uses normalized progress for SANA, SD1.5 and Wan, and native model times for SD3.5. Use `policy.allocation(...)` for normalized progress on every backbone. The [adapters](src/coda/adapters/) handle conversion to the generator's integration coordinates.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src tests examples
python -m ruff format --check src tests examples
```

The [MIT license](LICENSE) covers this project. See [third-party notices](THIRD_PARTY_NOTICES.md) for the GenODE components.
