"""PickScore logits for fitting. VQAScore and CLIPScore are evaluated on test pairs."""

import numpy as np
import torch
from PIL import Image


class ImageRewards:
    def __init__(self, assets, test):
        from transformers import AutoModel, AutoProcessor

        self.pick = (
            AutoModel.from_pretrained(assets["pick"], local_files_only=True).eval().to("cuda")
        )
        self.processor = AutoProcessor.from_pretrained(assets["processor"], local_files_only=True)
        self.test = test
        if test:
            import t2v_metrics
            from torchmetrics.multimodal import CLIPScore

            self.vqa = t2v_metrics.VQAScore(
                model="clip-flant5-xxl", device="cuda", cache_dir=assets["vqa_cache"]
            )
            self.clip = (
                CLIPScore(model_name_or_path="openai/clip-vit-large-patch14").eval().to("cuda")
            )

    @torch.inference_mode()
    def measure(self, prompt, paths):
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        pixels = self.processor(images=images, return_tensors="pt").to("cuda")
        tokens = self.processor(
            text=[prompt], padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to("cuda")
        visual = torch.nn.functional.normalize(self.pick.get_image_features(**pixels))
        text = torch.nn.functional.normalize(self.pick.get_text_features(**tokens))
        scores = (self.pick.logit_scale.exp() * (text @ visual.T)).flatten().tolist()
        output = [dict(PickScore=x) for x in scores]
        if self.test:
            alignment = self.vqa(images=list(map(str, paths)), texts=[prompt]).flatten().tolist()
            for row, image, vqa in zip(output, images, alignment, strict=True):
                self.clip.reset()
                pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).to("cuda")
                row.update(VQAScore=vqa, CLIPScore=self.clip(pixels, prompt).item())
        if not all(np.isfinite(list(r.values())).all() for r in output):
            raise ValueError("Non-finite terminal score")
        return output
