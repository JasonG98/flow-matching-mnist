import torch
from torch import Tensor

from flow_matching_mnist.solver.solver import Solver


class EulerSolver(Solver):
    """Euler 方法求解器."""

    @torch.no_grad()
    def sample(self, x_0: Tensor, y: Tensor, return_traj: bool = False) -> Tensor | tuple[Tensor, list[Tensor]]:
        self.model.eval()
        x = x_0
        dt = 1.0 / self.num_steps
        traj = [x.clone()] if return_traj else None

        for step in range(self.num_steps):
            t = torch.full((x.shape[0],), step * dt, device=x.device)
            x += dt * self.model(x, t, y)
            if traj:
                traj.append(x.clone())

        return (x, traj) if return_traj and traj is not None else x
