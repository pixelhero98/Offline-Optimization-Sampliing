import torch
from PIL import Image


def to_image(tensor):
    if tuple(tensor.shape) != (1, 3, 512, 512) or not torch.isfinite(tensor).all():
        raise ValueError("Invalid 512px decoded image")
    pixels = ((tensor[0].float().cpu().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return Image.fromarray(pixels.permute(1, 2, 0).numpy())
