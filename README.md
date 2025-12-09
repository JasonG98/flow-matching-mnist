# MNIST 条件流匹配生成器

English README is available at [README.en.md](README.en.md).

本项目实现了一个用于生成 MNIST 数字的类条件 Flow Matching 模型。

## 项目结构
- `flow_matching_mnist/data`: MNIST 数据加载与预处理
- `flow_matching_mnist/models`: 模型实现（`FlowMLP` 与 `UNet`）
- `flow_matching_mnist/solver`: 采样与训练用的求解器（Euler/Heun）
- `flow_matching_mnist/utils`: 配置管理与可视化工具
- `flow_matching_mnist/train.py`: 训练入口
- `flow_matching_mnist/generate.py`: 生成入口
- `configs/default.yaml`: 默认配置
- `samples/`: 示例输出（网格与轨迹）

## 环境与安装

建议使用 `uv` 管理依赖，也支持标准 `pip`。

```bash
# 使用 pip 安装依赖（开发模式）
pip install -e .

# 使用 uv 安装依赖
uv sync
```

## 快速开始

### 训练

```bash
# 使用默认配置（自动加载 configs/default.yaml）
python -m flow_matching_mnist.train

# 指定配置文件（可在默认基础上修改）
python -m flow_matching_mnist.train --config configs/default.yaml

# 通过命令行覆盖关键参数
python -m flow_matching_mnist.train \
  --epochs 20 --batch_size 256 --lr 1e-3 --save_interval 5
```

- 训练过程会自动选择设备（`mps/cuda/cpu`），并将输出保存到 `project_dir`（形如 `outputs/runs_XXX`）。
- 训练结束会保存：`ckpts/final.pt`、`loss_curve.png` 与 `config.yaml` 到该目录。

### 生成

```bash
# 从最终权重生成（若在同一 project_dir 下，可省略 --ckpt_path）
python -m flow_matching_mnist.generate --config outputs/runs_001/config.yaml

# 或显式指定检查点路径
python -m flow_matching_mnist.generate --ckpt_path outputs/runs_001/ckpts/final.pt
```

- 生成的网格图保存在 `project_dir/generated_grid.png`。
- 若在配置中将 `return_traj: true`，还会保存 `project_dir/trajectories.gif`。

## 配置说明

项目使用 `flow_matching_mnist/utils/config.py` 统一管理配置，支持 YAML 与命令行参数混合：

- 默认配置文件：`configs/default.yaml`
- 参数优先级：命令行参数 > 配置文件 > 代码默认值
- 训练结束会将最终配置写入 `project_dir/config.yaml`

常用参数（部分）：
- 模型：`model_type={flow_mlp|flow_unet}`、`time_dim`、`hidden_dim`、`channels`、`num_res_blocks`
- 求解器：`solver_type={euler|heun}`、`num_steps`、`sigma_min`
- 训练：`epochs`、`batch_size`、`lr`、`weight_decay`、`save_interval`
- 数据：`data_root`、`img_size`、`num_workers`
- 生成：`ckpt_path`、`n_per_class`（每类样本数，默认 10）

## 可视化与示例

示例输出（非训练结果，仅演示格式）：

![生成图像网格](samples/generated_grid.png)

![采样轨迹可视化](samples/trajectories.gif)

## 方法简介

本项目参考 **Conditional Flow Matching**（Lipman et al., 2023）与 **Rectified Flow**（Liu et al., 2023）：
- 概率路径：$p_t(x) = \text{Law}((1 - t) x_0 + t x_1)$，其中 $x_0 \sim \mathcal{N}(0, I)$，$x_1 \sim \text{Data}$。
- 向量场：$u_t(x \mid x_0, x_1) = x_1 - x_0$。
- 损失：$\mathbb{E}_{t, x_0, x_1} \| v_\theta(x_t, t, y) - (x_1 - x_0) \|^2$。
- 采样：积分 $\mathrm{d}x/\mathrm{d}t = v_\theta(x, t, y)$（Euler 或 Heun）。
