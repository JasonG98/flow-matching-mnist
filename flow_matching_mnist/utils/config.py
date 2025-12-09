import argparse
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).parent.parent.parent


def get_next_folder(sub_dir: str = "outputs", stem: str = "runs") -> Path:
    """获取下一个运行文件夹."""
    base_path = ROOT / sub_dir
    base_path.mkdir(parents=True, exist_ok=True)

    stem_len = len(stem)
    nums = [
        int(p.name[stem_len + 1 :])
        for p in base_path.iterdir()
        if p.is_dir() and p.name.startswith(stem) and p.name[stem_len + 1 :].isdigit()
    ]

    return base_path / f"{stem}_{max(nums, default=0) + 1:03d}"


@dataclass
class Config:
    """Flow Matching MNIST 配置."""

    # 模型配置
    model_type: str = "flow_unet"
    time_dim: int = 64
    num_classes: int = 10
    ## FlowMLP 配置
    hidden_dim: int = 128
    ## FlowUNet 配置
    in_channels: int = 1
    out_channels: int = 1
    channels: int = 64
    channel_multipliers: list[int] = field(default_factory=lambda: [1, 2, 4])
    num_res_blocks: int = 2

    # Flow Matching 配置
    num_steps: int = 1000
    sigma_min: float = 0.001
    solver_type: str = "euler"

    # 训练配置
    batch_size: int = 128
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 1e-5
    save_interval: int = 10

    # 数据配置
    data_root: str = "datasets"
    img_size: int = 28
    num_workers: int = 4

    # 输出配置
    project_dir: Path = field(default=None)  # type: ignore
    device: str = "auto"
    seed: int = 42

    # 生成配置
    ckpt_path: Path = field(default=None)  # type: ignore
    n_per_class: int = 10
    return_traj: bool = False

    def __post_init__(self):
        """初始化输出目录并验证参数."""
        if self.project_dir is None:
            self.project_dir = get_next_folder()
        self.project_dir = Path(self.project_dir)
        self.project_dir.mkdir(parents=True, exist_ok=True)

        # 选择计算设备
        if self.device == "auto":
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"

        self.validate()

    def validate(self):
        """验证配置参数的有效性."""
        # 模型配置验证
        assert self.model_type in ["flow_mlp", "flow_unet"], f"Unsupported model_type: {self.model_type}"
        assert self.time_dim > 0, "time_dim must be positive"
        assert self.num_classes > 0, "num_classes must be positive"

        # FlowMLP 配置验证
        if self.model_type == "flow_mlp":
            assert self.hidden_dim > 0, "hidden_dim must be positive"

        # FlowUNet 配置验证
        if self.model_type == "flow_unet":
            assert self.in_channels > 0, "in_channels must be positive"
            assert self.out_channels > 0, "out_channels must be positive"
            assert self.channels > 0, "channels must be positive"
            assert self.num_res_blocks > 0, "num_res_blocks must be positive"

        # Flow Matching 配置验证
        assert self.num_steps > 0, "num_steps must be positive"
        assert 0 <= self.sigma_min < 1, "sigma_min must be in [0, 1)"
        assert self.solver_type in ["euler", "heun"], f"Unsupported solver_type: {self.solver_type}"

        # 训练配置验证
        assert self.batch_size > 0, "batch_size must be positive"
        assert self.epochs > 0, "epochs must be positive"
        assert self.lr > 0, "lr must be positive"

    def save(self, path: Path | None = None) -> Path:
        """保存配置到 YAML."""
        if path is None:
            path = Path(self.project_dir) / "config.yaml"

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        config_dict = asdict(self)
        config_dict["project_dir"] = str(self.project_dir)
        config_dict["ckpt_path"] = str(self.ckpt_path) if self.ckpt_path else None

        with path.open("w", encoding="utf-8") as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)

        return path

    @classmethod
    def load(cls, path: Path | str) -> "Config":
        """从 YAML 加载配置."""
        path = Path(path)

        with path.open("r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)

        # 转换 project_dir
        if config_dict.get("project_dir"):
            config_dict["project_dir"] = Path(config_dict["project_dir"])

        # 转换 ckpt_path
        if config_dict.get("ckpt_path"):
            config_dict["ckpt_path"] = Path(config_dict["ckpt_path"])

        # 解析 channel_multipliers 为整数元组
        if "channel_multipliers" in config_dict:
            val = config_dict["channel_multipliers"]
            if isinstance(val, str):
                nums = [s.strip() for s in val.strip("()[]").split(",") if s.strip()]
                try:
                    config_dict["channel_multipliers"] = [int(x) for x in nums]
                except ValueError:
                    # 回退到默认值
                    config_dict.pop("channel_multipliers")

        return cls(**config_dict)

    def update(self, **kwargs) -> "Config":
        """更新配置参数."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
        return self

    def __str__(self) -> str:
        """返回配置的字符串表示."""
        lines = ["=" * 50, "Flow Matching MNIST Configuration", "=" * 50]

        # 按类别分组
        groups = {
            "Model": [
                "model_type",
                "time_dim",
                "num_classes",
                # FlowMLP
                "hidden_dim",
                # FlowUNet
                "in_channels",
                "out_channels",
                "channels",
                "channel_multipliers",
                "num_res_blocks",
            ],
            "Flow Matching": ["num_steps", "sigma_min", "solver_type"],
            "Training": ["batch_size", "epochs", "lr", "weight_decay", "save_interval"],
            "Data": ["data_root", "img_size", "num_workers"],
            "Inference": ["ckpt_path", "n_per_class", "return_traj"],
            "System": ["project_dir", "device", "seed"],
        }

        config_dict = asdict(self)

        for group_name, keys in groups.items():
            lines.append(f"\n[{group_name}]")
            for key in keys:
                if key in config_dict:
                    value = config_dict[key]
                    lines.append(f"  {key:20s}: {value}")

        lines.append("=" * 50)
        return "\n".join(lines)

    @classmethod
    def from_args(cls, args: argparse.Namespace | None = None) -> "Config":
        """从命令行参数创建或更新配置.

        使用方式:
        - 训练: python train.py --epochs 200 --lr 0.001
        - 推理: python inference.py --config experiments/exp001/config.yaml --batch_size 64
        """
        parser = argparse.ArgumentParser()

        # 加载已有配置
        parser.add_argument(
            "--config",
            "-c",
            type=str,
            default=ROOT / "configs" / "default.yaml",
            help="加载已有配置文件",
        )

        # 模型参数
        parser.add_argument("--model_type", type=str, choices=["flow_mlp", "flow_unet"], help="模型类型")
        parser.add_argument("--time_dim", type=int, help="时间嵌入维度")
        parser.add_argument("--num_classes", type=int, help="类别数")
        # FlowMLP
        parser.add_argument("--hidden_dim", type=int, help="隐藏层维度（FlowMLP）")
        # FlowUNet
        parser.add_argument("--in_channels", type=int, help="输入通道数（FlowUNet）")
        parser.add_argument("--out_channels", type=int, help="输出通道数（FlowUNet）")
        parser.add_argument("--channels", type=int, help="基础通道数（FlowUNet）")
        parser.add_argument("--num_res_blocks", type=int, help="残差块数量（FlowUNet）")

        # Flow Matching 参数
        parser.add_argument("--num_steps", type=int, help="采样步数")
        parser.add_argument("--sigma_min", type=float, help="最小噪声")
        parser.add_argument("--solver_type", type=str, choices=["euler", "heun"], help="求解器类型")

        # 训练参数
        parser.add_argument("--batch_size", type=int, help="批次大小")
        parser.add_argument("--epochs", type=int, help="训练轮数")
        parser.add_argument("--lr", type=float, help="学习率")
        parser.add_argument("--weight_decay", type=float, help="权重衰减")
        parser.add_argument("--save_interval", type=int, help="保存间隔")

        # 数据参数
        parser.add_argument("--data_root", type=str, help="数据根目录")
        parser.add_argument("--img_size", type=int, help="图像大小")
        parser.add_argument("--num_workers", type=int, help="数据加载线程数")

        # 输出参数
        parser.add_argument("--project_dir", type=str, help="输出目录")
        parser.add_argument("--device", type=str, help="设备")
        parser.add_argument("--seed", type=int, help="随机种子")

        # 生成参数
        parser.add_argument("--ckpt_path", type=str, help="检查点路径")
        parser.add_argument("--n_per_class", type=int, help="每类生成数量")

        if args is None:
            args = parser.parse_args()

        # 如果指定了配置文件，先加载
        config = cls.load(args.config) if args.config else cls()

        # 用命令行参数覆盖
        updates = {k: v for k, v in vars(args).items() if v is not None and k != "config"}
        config.update(**updates)

        return config


# ============ 使用示例 ============

if __name__ == "__main__":
    cfg = Config.from_args()
    # 示例 1: 训练时创建新配置
    print("=== 训练模式 ===")
    print(f"输出目录: {cfg.project_dir}")
    cfg.save()
    print(f"配置已保存: {cfg.project_dir / 'config.yaml'}")

    # 示例 2: 从命令行修改参数训练
    # python train.py --model_type flow_unet --epochs 200 --lr 0.001 --batch_size 256

    # 示例 3: 推理时加载已有配置
    print("\n=== 推理模式 ===")
    mock_args = argparse.Namespace(
        config=str(cfg.project_dir / "config.yaml"),
        batch_size=64,  # 推理时用更小的 batch
        num_steps=100,  # 推理时用更少的步数
    )
    inference_config = Config.from_args(mock_args)
    print(f"加载配置: {inference_config.project_dir}")
    print(f"批次大小: {inference_config.batch_size}")
    print(f"采样步数: {inference_config.num_steps}")
    print(f"模型类型: {inference_config.model_type}")

    print("\n" + str(inference_config))
