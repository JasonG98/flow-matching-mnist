import torch
import torch.nn as nn

from .embedding import SinusoidalEmbedding


def get_norm_groups(channels: int, max_groups: int = 8) -> int:
    """自动计算 GroupNorm 的组数."""
    num_groups = min(max_groups, channels)
    while channels % num_groups != 0:
        num_groups -= 1
    return num_groups


class ResBlock(nn.Module):
    """残差块（带时间条件）."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.time_mlp = nn.Linear(time_dim, out_ch)

        self.block1 = nn.Sequential(
            nn.GroupNorm(get_norm_groups(in_ch), in_ch), nn.SiLU(), nn.Conv2d(in_ch, out_ch, 3, padding=1)
        )

        self.block2 = nn.Sequential(
            nn.GroupNorm(get_norm_groups(out_ch), out_ch), nn.SiLU(), nn.Conv2d(out_ch, out_ch, 3, padding=1)
        )

        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        h = self.block2(h)
        return h + self.shortcut(x)


class DownBlock(nn.Module):
    """下采样块."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, num_res: int, downsample: bool):
        super().__init__()
        self.res_blocks = nn.ModuleList(
            [ResBlock(in_ch if i == 0 else out_ch, out_ch, time_dim) for i in range(num_res)]
        )
        self.downsample = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1) if downsample else None

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """前向传播.

        Args:
            x: (batch, in_ch, h, w) 输入张量
            t_emb: (batch, time_dim) 时间嵌入

        Returns:
            (batch, out_ch, h//2, w//2) 下采样后的张量
            (batch, out_ch, h, w) 跳跃连接张量
        """
        h = x
        for block in self.res_blocks:
            h = block(h, t_emb)

        skip = h
        if self.downsample:
            h = self.downsample(h)

        return h, skip


class UpBlock(nn.Module):
    """上采样块."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, num_res: int, upsample: bool):
        super().__init__()
        # 第一个 ResBlock 处理拼接后的通道（skip + 当前）
        self.res_blocks = nn.ModuleList(
            [
                ResBlock(in_ch * 2, out_ch, time_dim),  # 第一个处理拼接
                *[ResBlock(out_ch, out_ch, time_dim) for _ in range(num_res - 1)],
            ]
        )
        self.upsample = nn.ConvTranspose2d(out_ch, out_ch, 4, stride=2, padding=1) if upsample else None

    def forward(self, x: torch.Tensor, skip: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = torch.cat([x, skip], dim=1)  # 拼接 skip connection

        for block in self.res_blocks:
            h = block(h, t_emb)

        if self.upsample:
            h = self.upsample(h)

        return h


class UNet(nn.Module):
    """UNet for Flow Matching (MNIST 28x28)."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        channels: int = 64,
        channel_multipliers: list[int] | None = None,
        num_res_blocks: int = 2,
        time_dim: int = 64,
        num_classes: int = 10,
        *args,
        **kwargs,
    ):
        """初始化 UNet.

        Args:
            in_channels: 输入通道数 (默认: 1)
            out_channels: 输出通道数 (默认: 1)
            channels: 基础通道数 (默认: 64)
            channel_multipliers: 通道倍率列表 (默认: (1, 2, 4))
            num_res_blocks: 每个分辨率的残差块数 (默认: 2)
            time_dim: 时间嵌入维度 (默认: 64)
            num_classes: 类别数 (默认: 10)
            *args: 额外位置参数
            **kwargs: 额外关键字参数
        """
        super().__init__()

        if channel_multipliers is None:
            channel_multipliers = [1, 2, 4]

        # 时间和类别嵌入
        emb_dim = time_dim * 4
        self.time_embed = nn.Sequential(
            SinusoidalEmbedding(time_dim), nn.Linear(time_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim)
        )
        self.class_embed = nn.Embedding(num_classes, emb_dim)

        # 构建通道列表
        ch_list = [channels * m for m in channel_multipliers]

        # 下采样路径
        in_ch = in_channels
        self.down_blocks = nn.ModuleList()
        for i, out_ch in enumerate(ch_list):
            self.down_blocks.append(
                DownBlock(in_ch, out_ch, emb_dim, num_res_blocks, downsample=(i < len(ch_list) - 1))
            )
            in_ch = out_ch

        # 中间层
        self.mid_block1 = ResBlock(ch_list[-1], ch_list[-1], emb_dim)
        self.mid_block2 = ResBlock(ch_list[-1], ch_list[-1], emb_dim)

        # 上采样路径（通道数反向）
        self.up_blocks = nn.ModuleList()
        reversed_ch = list(reversed(ch_list))  # [256, 128, 64]

        for i in range(len(reversed_ch)):
            in_ch_up = reversed_ch[i]
            out_ch_up = reversed_ch[i + 1] if i < len(reversed_ch) - 1 else reversed_ch[i]

            self.up_blocks.append(
                UpBlock(in_ch_up, out_ch_up, emb_dim, num_res_blocks, upsample=(i < len(reversed_ch) - 1))
            )

        # 输出层
        self.out = nn.Sequential(
            nn.GroupNorm(get_norm_groups(channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, out_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """前向传播.

        Args:
            x: (B, 1, 28, 28) 噪声图像
            t: (B,) 时间步 [0, 1]
            y: (B,) 类别标签 [0-9].

        Returns:
            (B, 1, 28, 28) 预测的速度场
        """
        # 嵌入
        emb = self.time_embed(t) + self.class_embed(y)

        # 下采样
        skips = []
        h = x
        for block in self.down_blocks:
            h, skip = block(h, emb)
            skips.append(skip)

        # 中间层
        h = self.mid_block1(h, emb)
        h = self.mid_block2(h, emb)

        # 上采样
        for block in self.up_blocks:
            skip = skips.pop()
            h = block(h, skip, emb)

        return self.out(h)


# ============ 测试代码 ============
if __name__ == "__main__":
    model = UNet(in_ch=1, out_ch=1, ch=64, ch_mult=(1, 2, 4), num_res_blocks=2, time_dim=64, num_classes=10)

    # 测试
    batch_size = 4
    x = torch.randn(batch_size, 1, 28, 28)
    t = torch.rand(batch_size)
    y = torch.randint(0, 10, (batch_size,))

    output = model(x, t, y)

    print(f"输入: {x.shape} → 输出: {output.shape}")
    print(f"参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # 测试梯度
    loss = output.mean()
    loss.backward()
    print("✓ 梯度反向传播成功")
