from .embedding import SinusoidalEmbedding
from .flow_mlp import FlowMLP
from .flow_unet import UNet


def build_model(name: str, **kwargs):
    """获取模型实例.

    Args:
        name: 模型名称（"mlp"或"unet"）
        **kwargs: 模型初始化参数

    Returns:
        模型实例
    """
    n = name.lower()
    if n in ("mlp", "flow_mlp"):
        return FlowMLP(**kwargs)
    if n in ("unet", "u-net", "flow_unet"):
        return UNet(**kwargs)
    raise ValueError(f"Unknown model: {name}")


__all__ = [
    "FlowMLP",
    "UNet",
    "build_model",
    "SinusoidalEmbedding",
]
