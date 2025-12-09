# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn


class Solver(ABC, nn.Module):
    """抽象求解器基类."""

    def __init__(self, model: nn.Module, num_steps: int = 1000, sigma_min: float = 0.001):
        super().__init__()
        self.model = model
        self.num_steps = num_steps
        self.sigma_min = sigma_min

    @abstractmethod
    def sample(self, x_0: Tensor, y: Tensor, return_traj: bool = False) -> Tensor | tuple[Tensor, list[Tensor]]:
        """从初始状态采样.

        Args:
            x_0: 初始噪声，None 则自动生成
            y: 类别标签
            return_traj: 是否返回轨迹. Defaults to False.

        Returns:
            采样结果，(B, 1, 28, 28) 或 (B, 1, 28, 28, num_steps)
        """
        ...

    def compute_loss(self, x_1: Tensor, y: Tensor) -> Tensor:
        """Flow Matching 损失.

        Args:
            x_1: 目标状态 (batch_size, channels, height, width)
            y: 类别标签 (batch_size,)

        Returns:
            损失值
        """
        # x_0 ~ N(0, I)
        x_0 = torch.randn_like(x_1)

        # t ~ U[0, 1]
        t = torch.rand(x_1.shape[0], device=x_1.device)

        # 插值：x_t = (1-t)*x_0 + t*x_1 + noise
        t_exp = t[:, None, None, None]
        noise = torch.randn_like(x_1) * self.sigma_min
        x_t = (1 - t_exp) * x_0 + t_exp * x_1 + noise

        # 目标速度：v = x_1 - x_0
        target_v = x_1 - x_0

        # 预测速度
        pred_v = self.model(x_t, t, y)

        return torch.nn.functional.mse_loss(pred_v, target_v)
