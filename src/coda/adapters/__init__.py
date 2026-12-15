"""Native generator integrations. Heavy dependencies are imported per runtime."""

import torch


def make_adapter(backbone, solver, assets):
    if not torch.cuda.is_available():
        raise RuntimeError("Native generation requires CUDA")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if backbone == "sana":
        from .sana import Sana

        return Sana(assets)
    if backbone == "sd15":
        from .sd15 import SD15

        return SD15(assets)
    if backbone == "sd35":
        from .sd35 import SD35

        return SD35(assets)
    if backbone in ("wan21", "wan22"):
        from .wan import Wan

        return Wan(backbone, solver, assets)
    raise ValueError(f"Unsupported backbone {backbone}")
