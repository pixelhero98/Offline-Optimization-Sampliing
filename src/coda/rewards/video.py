"""VideoReward Overall with the published normalization and PyTorch SDPA."""

from unittest.mock import patch

import numpy as np
import torch


class VideoReward:
    def __init__(self, assets):
        import inference

        read_config = inference.load_configs_from_json
        training_config = inference.TrainingConfig

        def configured(path):
            data = read_config(path)
            data[2]["model_name_or_path"] = assets["reward_base"]
            data[2]["model_revision"] = assets["reward_revision"]
            return data

        def sdpa_config(**kwargs):
            kwargs["disable_flash_attn2"] = True
            return training_config(**kwargs)

        with (
            patch.object(inference, "load_configs_from_json", configured),
            patch.object(inference, "TrainingConfig", sdpa_config),
        ):
            self.scorer = inference.VideoVLMRewardInference(assets["reward"], device="cuda")
        self.scorer.model.eval().requires_grad_(False)

    def measure(self, prompt, paths):
        return [self.score(path, prompt) for path in paths]

    @torch.inference_mode()
    def score(self, path, prompt):
        result = self.scorer.reward([str(path)], [prompt], use_norm=True)[0]
        if not all(np.isfinite(list(result.values()))):
            raise ValueError("Nonfinite VideoReward output")
        if not np.isclose(result["Overall"], sum(result[k] for k in ("VQ", "MQ", "TA"))):
            raise ValueError("VideoReward overall aggregation mismatch")
        return {key: float(value) for key, value in result.items()}
