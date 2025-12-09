import torch

from flow_matching_mnist.models import build_model
from flow_matching_mnist.solver import build_solver
from flow_matching_mnist.utils.config import Config
from flow_matching_mnist.utils.visualize import plot_trajectories, save_image_grid


def generate():
    """生成 Flow Matching MNIST 样本."""
    # 选择计算设备
    cfg = Config.from_args()
    print(f"Using device: {cfg.device}")

    # 加载模型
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

    if not cfg.ckpt_path:
        # 如果未指定 ckpt_path，尝试从 project_dir 加载 final.pt
        potential_path = cfg.project_dir / "final.pt"
        if potential_path.exists():
            cfg.ckpt_path = potential_path
        else:
            print(f"Checkpoint not found. Please specify --ckpt_path or ensure final.pt exists in {cfg.project_dir}")
            return

    if not cfg.ckpt_path.exists():
        print(f"Checkpoint not found at {cfg.ckpt_path}")
        return

    print(f"Loading checkpoint from {cfg.ckpt_path}")
    ckpt = torch.load(cfg.ckpt_path, map_location=cfg.device)
    model.load_state_dict(ckpt)
    model.eval()

    # 生成条件样本 (每个类别 n_per_class 个)
    n_per_class = cfg.n_per_class
    classes = torch.arange(10, device=cfg.device).repeat_interleave(n_per_class)
    # x0 数量 = 10 * n_per_class
    x0 = torch.randn(10 * n_per_class, cfg.in_channels, cfg.img_size, cfg.img_size, device=cfg.device)

    print(f"Generating {10 * n_per_class} samples...")
    samples, traj = solver.sample(x0, classes, cfg.return_traj)

    # 保存网格
    save_path = cfg.project_dir / "generated_grid.png"
    save_image_grid(samples, save_path, nrow=n_per_class)
    print(f"Saved generated grid to {save_path}")

    # 绘制少量样本的轨迹 (每个数字一个)
    if cfg.return_traj and traj is not None:
        traj_indices = [i * n_per_class for i in range(10)]  # 0, 10, 20...
        traj_path = cfg.project_dir / "trajectories.gif"
        plot_trajectories(traj, traj_path, indices=traj_indices)
        print(f"Saved trajectories to {traj_path}")


if __name__ == "__main__":
    generate()
