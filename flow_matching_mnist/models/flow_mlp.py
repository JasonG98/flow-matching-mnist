import torch
import torch.nn as nn

from .embedding import SinusoidalEmbedding


class FlowMLP(nn.Module):
    def __init__(
        self,
        img_size: int = 28,
        hidden_dim: int = 512,
        time_dim: int = 64,
        num_classes: int = 10,
        *args,
        **kwargs,
    ):
        """初始化 FlowMLP.

        Args:
            img_size: 图像大小 (默认: 28)
            hidden_dim: 隐藏层维度 (默认: 512)
            time_dim: 时间嵌入维度 (默认: 64)
            num_classes: 类别数 (默认: 10)
            *args: 额外位置参数
            **kwargs: 额外关键字参数
        """
        super().__init__()

        self.time_embed = SinusoidalEmbedding(dim=time_dim)
        self.cond_embed = nn.Embedding(num_classes, time_dim)

        # 输入维度 = 通道数 * 图像大小 * 图像大小
        input_dim = 1 * img_size * img_size

        # 连接 x, 时间嵌入, 类别嵌入
        in_dim = input_dim + 2 * time_dim

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """FlowMLP 的前向计算.

        Args:
            x: (B, 1, 28, 28) 噪声图像
            t: (B,) 时间步 [0, 1]
            y: (B,) 类别标签 [0-9].

        Returns:
            (B, 1, 28, 28) 预测的速度场
        """
        # 展平输入
        x = x.view(-1, x.shape[-1])

        t_emb = self.time_embed(t)  # [B, time_dim]
        y_emb = self.cond_embed(y)  # [B, time_dim]

        # 拼接输入
        inp = torch.cat([x, t_emb, y_emb], dim=1)

        return self.net(inp).view(x.shape)
