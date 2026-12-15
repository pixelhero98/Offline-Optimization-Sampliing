# Running CODA with a frozen generator

Start with the [CPU example](../examples/quickstart.py) to check the core installation. For a real run, choose one of the [ten configurations](../configs/), stage the corresponding model and scorer assets, then follow the [command sequence](../README.md#experiments). A configuration trains one policy at one solver and budget.

## Environments

Use Python 3.11 and a CUDA build of PyTorch compatible with the native model. Install CODA in each environment from the repository root. The extras provide adapter dependencies. Install each native project's additional requirements alongside them. Keep the generation and scoring environments separate because they require different versions of Transformers and Diffusers.

| Stage | Installation | Additional source or assets |
|---|---|---|
| Prepare, fit, image report | `python -m pip install .` | None |
| SANA collection | `python -m pip install ".[image]"` | SANA source and its native dependencies |
| SD1.5 collection | `python -m pip install .` | LD3 environment with Pillow and taming-transformers |
| SD3.5 collection | `python -m pip install ".[image]"` | Diffusers model directory |
| Image scoring | `python -m pip install ".[image-score]"` | PickScore, CLIP and VQAScore snapshots |
| Wan collection | `python -m pip install ".[video]"` | One matching Wan source tree |
| Video scoring | `python -m pip install ".[video-score]"` | VideoAlign source, VideoReward and Qwen2-VL |
| VBench and video report | `python -m pip install .` | VBench environment, evaluator checkpoints and aggregation scripts |

The examples below use directories relative to the repository root. Keep the working directory fixed across environments or use absolute paths in your local asset file. Put upstream code in the ignored `sources/` directory. Supply your own datasets and frozen model snapshots. The fitting stage creates the CODA policy. Follow the upstream licenses and access requirements. Use trusted model snapshots, particularly for native loaders that read serialized Python objects.

## Prompt inputs

For COCO, pass a captions JSON file with an `annotations` array of objects containing `id`, `image_id` and `caption`. To supply an existing split, use a JSON object with arrays named `train`, `validation` and `test`. Each entry needs `image_id`, `caption_id` and `prompt` or `caption`. The default sizes are 80, 20 and 100 distinct source images. CODA checks for repeated image IDs and repeated captions after case folding and whitespace normalization.

For video, use `vbench/VBench_full_info.json` from the VBench source. CODA preserves dimension labels and auxiliary annotations, balances dimension coverage and reserves 100 test prompts before allocating 120 training and 30 validation prompts.

The manifest records the input file hash, selected prompts, reference pool and per-prompt assignments. Replicate seeds are derived from the CODA prompt identifier and each configured base seed. Save the manifest with the results. The same policy can replay a supplied embedding and latent independently of how the prompt panel was selected.

## Image assets

A complete `sana.local.json` looks like this.

```json
{
  "model": "assets/sana",
  "sana_config": "sources/Sana/configs/sana_config/512ms/Sana_600M_img512.yaml",
  "sana_text": "assets/gemma",
  "sana_vae": "assets/vae",
  "pick": "assets/pickscore",
  "processor": "assets/processor",
  "vqa_cache": "assets/hub"
}
```

Use the same three scoring keys for every image model. Paths to models refer to unpacked snapshot directories. To stage a snapshot with the Hugging Face CLI, for example, run

```bash
hf download yuvalkirstain/PickScore_v1 --revision a4e4367c6dfa7288a00c550414478f865b875800 \
  --include config.json model.safetensors --local-dir assets/pickscore
hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K --revision 1c2b8495b28150b8a4922ee1c8edee224c284c0c \
  --include "*.json" "*.txt" --local-dir assets/processor
```

- **SANA** uses [Sana](https://github.com/NVlabs/Sana/tree/6c3aeea94945692a902df8db25327eba040b5d91) on `PYTHONPATH`. The model directory must contain `checkpoints/Sana_600M_512px_MultiLing.pth`. The adapter uses the native 512 px configuration and guidance scale 4.5.
- **SD1.5** uses [LD3](https://github.com/vinhsuhi/LD3/tree/ec1bf603fb19696966ca30198ed209ae6488a3e5). Include both its root and `src/taming-transformers` on `PYTHONPATH`. Replace the three `sana_*` entries with `"ld3_config": "sources/LD3/configs/stable-diffusion/v1-inference.yaml"`. Set `model` to the directory containing `v1-5-pruned-emaonly.ckpt`. Cache the CLIP text encoder for the native loader.
- **SD3.5** needs only `model` and the three common scoring keys. Set `model` to a complete SD3.5 Medium Diffusers snapshot. The adapter runs in bfloat16 with a shifted FlowMatch Euler schedule.

| Local key | Hugging Face repository | Reference revision |
|---|---|---|
| SANA model | `Efficient-Large-Model/Sana_600M_512px` | `74fe47d31d67e318ffbc0d7b81200d667001e2b5` |
| sana_text | `Efficient-Large-Model/gemma-2-2b-it` | `569d9809d0c8b6722d4d31b5a77a2ec7a400650a` |
| sana_vae | `mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers` | `6f7b3f3b289a439a11ef4fb1034989fd4b9a4766` |
| SD1.5 model | `stable-diffusion-v1-5/stable-diffusion-v1-5` | `451f4fe16113bff5a5d2269ed5ad43b0592e9a14` |
| SD3.5 model | `stabilityai/stable-diffusion-3.5-medium` | `176701ef482b98425535f17ec987630f110c313c` |

The fitting reward is the scaled cosine logit from PickScore before softmax over images. The test scorer also runs TorchMetrics CLIPScore and `t2v-metrics` VQAScore with `clip-flant5-xxl`. Set `HF_HOME` to the parent of the Hub cache, for example `export HF_HOME="$PWD/assets"` for the JSON above. Use the standard Hugging Face cache layout for these models. The metric libraries resolve model names through that cache, so check the cached revisions before running offline.

| Test dependency | Reference revision |
|---|---|
| `openai/clip-vit-large-patch14` | `32bd64288804d66eefd0ccbe215aa642df71cc41` |
| `zhiqiulin/clip-flant5-xxl` | `89bad6fffe1126b24d4360c1e1f69145eb6103aa` |
| `google/flan-t5-xxl` | `ae7c9136adc7555eeccc78cdd960dfd60fb346ce` |
| `openai/clip-vit-large-patch14-336` | `ce19dc912ca5cd21c8a653c79e251e808ccabcd1` |

## Video assets

For `wan.local.json`, choose the model directory for the configured Wan version. The revision in the JSON belongs to the Qwen base model.

```json
{
  "model": "assets/wan21",
  "reward": "assets/video-reward",
  "reward_base": "assets/qwen2-vl",
  "reward_revision": "1860c46f12b7449d0f5b426a7474ab715342bc65"
}
```

| Key | Hugging Face repository | Reference revision |
|---|---|---|
| Wan2.1 model | `Wan-AI/Wan2.1-T2V-1.3B` | `37ec512624d61f7aa208f7ea8140a131f93afc9a` |
| Wan2.2 model | `Wan-AI/Wan2.2-TI2V-5B` | `921dbaf3f1674a56f47e83fb80a34bac8a8f203e` |
| reward | `KlingTeam/VideoReward` | `4f26600130683e6f1de9f5d463887f28e8ef995c` |
| reward_base | `Qwen/Qwen2-VL-2B-Instruct` | `1860c46f12b7449d0f5b426a7474ab715342bc65` |

For generation, add either [Wan2.1](https://github.com/Wan-Video/Wan2.1/tree/9737cba9c1c3c4d04b33fcad41c111989865d315) or [Wan2.2](https://github.com/Wan-Video/Wan2.2/tree/1ea34ff48f87168174e12956e200b1d908b1c5ff) to `PYTHONPATH`. Both expose the module `wan`. Use one at a time. Wan2.1 generates 49 frames at 832 × 480 and 16 fps. Wan2.2 generates 49 frames at 1280 × 704 and 24 fps. PyAV needs an encoder with `libx264` support.

For scoring, put [VideoAlign](https://github.com/KlingAIResearch/VideoAlign/tree/219ab9db64c045e5181a2202d11f686439351292) on `PYTHONPATH` so that `inference.py` is importable. CODA uses the normalized sum of visual quality, motion quality and text alignment.

For `coda vbench` and the video report, put [VBench](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490) and its `scripts` directory on `PYTHONPATH`. Stage the official evaluator checkpoints under `VBENCH_CACHE_DIR` and install the dependencies for all 16 dimensions. The report lists each method's total, quality, semantic and dimension scores for the selected subset. Coverage records the number scored and the number requested. Some evaluators, including color, can exclude clips without a qualifying detection.

## Artifacts and recovery

- Run one stage at a time in each run directory. Collection saves each media file with its initial latent hash, masses, decoded grid, executed times and forward counts. A completed comparison group has a `scores.json` file.
- Repeating a stage validates existing records before reuse. Keep model snapshots, environments and asset JSON fixed. CODA hashes the asset file itself. Replacing model weights under an existing path requires a new run.
- Fitting writes progress every 100 steps and at the final step. Resume with the original device type. Keep `fit/policy.pt` for standalone inference. It includes the input normalization. Test collection also checks `fit/selected.json` against the policy and manifest.
- `report.json` contains CODA minus uniform differences and 95% percentile intervals for per-sample metrics, using 10,000 bootstrap draws over prompts. Each draw keeps both seeds together. The VBench aggregate uses its own dimension weights. `observations.jsonl` preserves the per-sample evidence.
