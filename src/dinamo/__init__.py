"""DINaMo: trajectory-unsupervised physics-informed neural MD solver."""

from .config import MDConfig
from .lammps_io import load_ic_and_config
from .network import TrajectoryNetwork
from .physics import EfficientPhysicsLoss, SmoothedCutoffPhysicsLoss, build_physics_loss
from .trainer import MDPINNTrainer
from .weighting import AugmentedLagrangianPower, CausalWeighting

__all__ = [
    "MDConfig",
    "TrajectoryNetwork",
    "EfficientPhysicsLoss",
    "SmoothedCutoffPhysicsLoss",
    "build_physics_loss",
    "CausalWeighting",
    "AugmentedLagrangianPower",
    "MDPINNTrainer",
    "load_ic_and_config",
]

__version__ = "1.0.0"
