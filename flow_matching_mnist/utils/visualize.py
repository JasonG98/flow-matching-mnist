import matplotlib as mpl
import matplotlib.pyplot as plt
import torch
import torchvision.utils as vutils
from matplotlib.animation import PillowWriter

mpl.use("Agg")


def _to_image(x):
    """标准化为 [C,H,W]."""
    if x.dim() == 1:
        return x.view(1, 28, 28)
    if x.dim() == 2:
        return x.unsqueeze(0)
    return x


def save_image_grid(images, path, nrow=10, normalize=True):
    """保存图像网格.

    Args:
        images: 输入张量, 形状为 (B, D) 或 (B, C, H, W), 表示待保存的图像.
        path: 图像网格的保存路径.
        nrow: 每行显示的图像数量.
        normalize: 是否对图像像素值进行归一化.
    """
    if images.dim() == 2:
        # 重塑为 [B, 1, 28, 28]
        images = images.view(-1, 1, 28, 28)

    vutils.save_image(images, path, nrow=nrow, normalize=normalize, value_range=(-1, 1))


def plot_trajectories(traj, path, indices=None):
    """绘制样本演化轨迹.

    Args:
        traj: [B, D] 张量的列表, 每个张量表示一个时间步的样本状态.
        path: 图像保存路径.
        indices: 需要绘制的样本索引. Defaults to None.
    """
    if indices is None:
        indices = [0]

    is_gif = str(path).lower().endswith(".gif")

    # -----------------------------
    #       静态图版本
    # -----------------------------
    if not is_gif:
        n_steps = len(traj) - 1
        t_points = [0, 0.25, 0.5, 0.75, 1.0]
        step_ids = [min(int(t * n_steps), n_steps) for t in t_points]

        images = []
        for i in indices:
            for s in step_ids:
                images.append(_to_image(traj[s][i]))

        if len(images) == 0:
            return

        vutils.save_image(
            torch.stack(images),
            path,
            nrow=len(t_points),
            normalize=True,
            value_range=(-1, 1),
            padding=2,
        )
        return

    # -----------------------------
    #           GIF 版本
    # -----------------------------
    # 先预生成每一帧的 grid
    frames = []
    for step in traj:
        batch = torch.stack([_to_image(step[i]) for i in indices])
        grid = vutils.make_grid(
            batch,
            nrow=len(indices),
            normalize=True,
            value_range=(-1, 1),
            padding=2,
        )
        frames.append(grid)

    # 初始化画布
    fig, ax = plt.subplots(figsize=(len(indices) * 2, 2))
    ax.axis("off")
    img_artist = ax.imshow(frames[0].permute(1, 2, 0).cpu().numpy(), animated=True)

    def update(frame):
        img_artist.set_array(frame.permute(1, 2, 0).cpu().numpy())
        return (img_artist,)

    anim = mpl.animation.FuncAnimation(fig, update, frames=frames, interval=10, blit=True)

    anim.save(path, writer=PillowWriter(fps=25))
    plt.close(fig)
