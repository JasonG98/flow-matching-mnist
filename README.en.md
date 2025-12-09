# MNIST Conditional Flow Matching Generator

## Overview

This project implements a class-conditional Flow Matching model for MNIST digit generation.

## Project Structure
- `flow_matching_mnist/data`: MNIST data loading and preprocessing
- `flow_matching_mnist/models`: Model implementations (`FlowMLP` and `UNet`)
- `flow_matching_mnist/solver`: ODE solvers for training and sampling (Euler/Heun)
- `flow_matching_mnist/utils`: Configuration and visualization utilities
- `flow_matching_mnist/train.py`: Training entry
- `flow_matching_mnist/generate.py`: Generation entry
- `configs/default.yaml`: Default configuration
- `samples/`: Example outputs (grid and trajectories)

## Setup

Use `uv` for dependency management, or standard `pip`.

```bash
# Install with pip (editable)
pip install -e .

# Or sync with uv
uv sync
```

## Quick Start

### Training

```bash
# Use default config (auto loads configs/default.yaml)
python -m flow_matching_mnist.train

# Specify a config file
python -m flow_matching_mnist.train --config configs/default.yaml

# Override key arguments via CLI
python -m flow_matching_mnist.train \
  --epochs 20 --batch_size 256 --lr 1e-3 --save_interval 5
```

- The training script auto-selects device (`mps/cuda/cpu`) and writes outputs to `project_dir` (e.g., `outputs/runs_XXX`).
- It saves `ckpts/final.pt`, `loss_curve.png`, and `config.yaml` inside `project_dir`.

### Sampling

```bash
# Generate using the saved config (preferred)
python -m flow_matching_mnist.generate --config outputs/runs_001/config.yaml

# Or specify checkpoint explicitly
python -m flow_matching_mnist.generate --ckpt_path outputs/runs_001/ckpts/final.pt
```

- The generated grid is saved to `project_dir/generated_grid.png`.
- If `return_traj: true` in config, a GIF is saved to `project_dir/trajectories.gif`.

## Configuration

Unified configuration is managed in `flow_matching_mnist/utils/config.py`, supporting a mix of YAML and CLI:

- Default file: `configs/default.yaml`
- Priority: CLI > Config file > Code defaults
- Final config is written to `project_dir/config.yaml` after training

Selected parameters:
- Model: `model_type={flow_mlp|flow_unet}`, `time_dim`, `hidden_dim`, `channels`, `num_res_blocks`
- Solver: `solver_type={euler|heun}`, `num_steps`, `sigma_min`
- Training: `epochs`, `batch_size`, `lr`, `weight_decay`, `save_interval`
- Data: `data_root`, `img_size`, `num_workers`
- Generation: `ckpt_path`, `n_per_class` (samples per class, default 10)

## Visualization

Example outputs (for illustration):

![Generated grid](samples/generated_grid.png)

![Sampling trajectories](samples/trajectories.gif)

## Method

We follow **Conditional Flow Matching** (Lipman et al., 2023) and **Rectified Flow** (Liu et al., 2023):
- Probability path: $p_t(x) = \text{Law}((1 - t) x_0 + t x_1)$ where $x_0 \sim \mathcal{N}(0, I)$ and $x_1 \sim \text{Data}$.
- Vector field: $u_t(x \mid x_0, x_1) = x_1 - x_0$.
- Loss: $\mathbb{E}_{t, x_0, x_1} \| v_\theta(x_t, t, y) - (x_1 - x_0) \|^2$.
- Sampling: integrate $\mathrm{d}x/\mathrm{d}t = v_\theta(x, t, y)$ (Euler or Heun).
