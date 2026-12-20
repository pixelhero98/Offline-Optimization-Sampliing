# CODA

CODA learns **where to spend a fixed number of solver evaluations** when sampling a frozen image or video generator. A small deterministic policy reads a prompt embedding and the actual initial Gaussian latent. It predicts 64 positive time-bin masses. Inverse-CDF decoding turns those masses into a sampling grid for the chosen solver.

## Quick start

Use Python 3.11 or later. From the repository root, install the package in an activated virtual environment and run the CPU example.

```bash
python -m pip install .
python examples/quickstart.py
```

The [example](examples/quickstart.py) uses the default family references and a numerical reward on synthetic inputs. It fits both networks for 20 steps each, reloads the selected policy and prints its five Euler nodes. It needs only the core package and runs offline after installation.

## How it works

1. **Collect paired references.** Use uniform plus one density from each of seven geometric families. Rotate the references across prompts and reuse the same starting latent for every density in a prompt–seed group.
2. **Fit a scalar surrogate.** Subtract the mean reward of the other references in the group from each reward. Train a Transformer with within-group pairwise ranking and Huber regression. Select its checkpoint and Gibbs temperature by validation mixture regret.
3. **Fit the policy.** Form a Gibbs-weighted mean of the reference bin masses. Minimize forward KL from this anchor to the policy, with a refinement term differentiated through the frozen surrogate. Inference needs only the selected policy.
4. **Evaluate paired samples.** Compare CODA and uniform using identical initial noise on held-out prompts. Report paired differences and 95% bootstrap intervals by resampling whole prompts with all their seeds.

All supplied image and video configurations use **family sampling**. To select references by unconstrained expected Wasserstein distance instead, pass `--reference-method mc_w1` to `coda prepare`. See [reference design](docs/workflows.md#reference-design) for sampling budgets and small grid spaces.

The surrogate and policy use the same [dimension-matched average pooling](docs/workflows.md#initial-noise-conditioning) of the starting latent. CODA fits normalization on training groups and balances the text and noise blocks before combining them with the solver and evaluation budget.

Both networks use two pre-normalized Transformer layers, width 128, four attention heads and a 256-wide feed-forward block. The supplied configurations use 2,000 steps per network. During 1,200 steps of behavior cloning (BC), CODA checks forward KL on validation groups every 10 steps. It restores the **lowest validation KL** checkpoint with its optimizer and random states, then runs 800 refinement updates at fixed `eta = 0.05`.

CODA compares the selected BC policy with every tenth refinement checkpoint using `selection_eta × mean normalized surrogate score − mean forward KL`. The selection weight defaults to 0.05 independently of training `eta`. When comparing different refinement strengths, vary `eta` and keep `selection_eta` fixed. Only a strict improvement replaces BC. See [checkpoint selection](docs/workflows.md#validation-and-checkpoint-selection) for the two selection rules and saved histories.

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
