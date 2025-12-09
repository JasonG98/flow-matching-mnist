import torch
from torch import Tensor

from flow_matching_mnist.solver.solver import Solver


class HeunSolver(Solver):
    """Heun 方法求解器（二阶 RK）."""

    @torch.no_grad()
    def sample(self, x_0: Tensor, y: Tensor, return_traj: bool = False) -> Tensor | tuple[Tensor, list[Tensor]]:
        self.model.eval()
        x = x_0
        dt = 1.0 / self.num_steps
        traj = [x.clone()] if return_traj else None

        for step in range(self.num_steps):
            t = torch.full((x.shape[0],), step * dt, device=x.device)

            # 预测
            v1 = self.model(x, t, y)
            x_pred = x + dt * v1

            # 校正
            t_next = t + dt
            v2 = self.model(x_pred, t_next, y)
            x = x + dt * (v1 + v2) / 2

            if traj:
                traj.append(x.clone())

        return (x, traj) if return_traj and traj is not None else x
