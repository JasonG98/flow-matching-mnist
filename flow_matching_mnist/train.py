"""训练入口.

根据配置构建数据加载器、模型与优化器, 并执行训练过程. 保持与 models、solver、config 的接口一致性.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torch import nn
from tqdm import tqdm

from flow_matching_mnist.data.mnist import get_dataloader
from flow_matching_mnist.models import build_model
from flow_matching_mnist.solver import build_solver
from flow_matching_mnist.utils.config import Config

mpl.use("Agg")


def save_checkpoint(model: nn.Module, ckpt_dir: Path, name: str) -> Path:
    """保存模型检查点."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / name
    torch.save(model.state_dict(), path)
    return path


def train() -> None:
    """执行训练流程."""
    cfg = Config.from_args()
    print(f"Using device: {cfg.device}")

    ckpt_dir = cfg.project_dir / "ckpts"
    dataloader = get_dataloader(root=cfg.data_root, batch_size=cfg.batch_size, train=True, num_workers=cfg.num_workers)
    model = build_model(
        cfg.model_type,
        time_dim=cfg.time_dim,
        num_classes=cfg.num_classes,
        img_size=cfg.img_size,
        hidden_dim=cfg.hidden_dim,
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        channels=cfg.channels,
        channel_multipliers=cfg.channel_multipliers,
        num_res_blocks=cfg.num_res_blocks,
    ).to(cfg.device)
    solver = build_solver(
        cfg.solver_type,
        model=model,
        num_steps=cfg.num_steps,
        sigma_min=cfg.sigma_min,
    )
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    model.train()
    epoch_losses: list[float] = []
    for epoch in range(cfg.epochs):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{cfg.epochs}")
        avg_loss = 0.0
        for x, y in pbar:
            x, y = x.to(cfg.device), y.to(cfg.device)

            optimizer.zero_grad(set_to_none=True)
            loss = solver.compute_loss(x, y)
            loss.backward()
            optimizer.step()

            avg_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss /= len(dataloader)
        print(f"Epoch {epoch + 1} Average Loss: {avg_loss:.6f}")
        epoch_losses.append(avg_loss)

        if (epoch + 1) % cfg.save_interval == 0:
            path = save_checkpoint(model, ckpt_dir, f"ckpt_epoch_{epoch + 1}.pt")
            print(f"Saved checkpoint to {path}")

    cfg.ckpt_path = save_checkpoint(model, ckpt_dir, "final.pt")
    cfg.save()

    # 绘制损失曲线
    curve_path = cfg.project_dir / "loss_curve.png"
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, cfg.epochs + 1), epoch_losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Average Loss")
    plt.title("Training Loss Curve")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(curve_path)
    plt.close()
    print(f"Saved loss curve to {curve_path}")


if __name__ == "__main__":
    train()
