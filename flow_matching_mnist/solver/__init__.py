from torch import nn

from .euler_solver import EulerSolver
from .heun_solver import HeunSolver
from .solver import Solver


def build_solver(solver_type: str, model: nn.Module, **kwargs) -> Solver:
    """工厂函数：创建求解器."""
    solvers = {"euler": EulerSolver, "heun": HeunSolver}

    if solver_type not in solvers:
        raise ValueError(f"Unknown solver: {solver_type}. Choose from {list(solvers.keys())}")

    return solvers[solver_type](model, **kwargs)


__all__ = ["HeunSolver", "EulerSolver", "Solver", "build_solver"]
