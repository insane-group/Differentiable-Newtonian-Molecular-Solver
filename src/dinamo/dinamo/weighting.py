"""Causal weighting and the augmented-Lagrangian power constraint."""

from typing import Dict

import numpy as np
import torch


class CausalWeighting:
    """Causal weights from the cumulative earlier-time residual."""

    def __init__(self, epsilon: float = 1.0):
        self.epsilon = epsilon

    def compute_weights(self, time_losses: torch.Tensor) -> torch.Tensor:
        time_losses = torch.nan_to_num(time_losses, nan=0.0, posinf=1.0e6, neginf=0.0)
        cumsum = torch.cumsum(time_losses, dim=0)
        cumsum = torch.cat([torch.zeros(1, device=time_losses.device), cumsum[:-1]])
        logits = torch.clamp(-self.epsilon * cumsum, min=-80.0, max=0.0)
        weights = torch.exp(logits)
        # Keep mean weight at 1.
        weights = weights / weights.sum().clamp_min(1e-8) * len(weights)
        return weights


class AugmentedLagrangianPower:
    """Augmented-Lagrangian constraint on mean normalized power."""

    def __init__(
        self,
        lambda_init: float = 0.0,
        mu_init: float = 1.0,
        mu_growth: float = 1.5,
        mu_max: float = 1.0e5,
        update_every: int = 50,
        warmup_epochs: int = 150,
        warmup_weight: float = 0.05,
        violation_clip: float = 100.0,
    ):
        self.lam = float(lambda_init)
        self.mu = float(mu_init)
        self.mu_growth = float(mu_growth)
        self.mu_max = float(mu_max)
        self.update_every = int(update_every)
        self.warmup_epochs = int(warmup_epochs)
        self.warmup_weight = float(warmup_weight)
        self.violation_clip = float(violation_clip)

    def compute_loss(self, power_per_time: torch.Tensor, epoch: int) -> torch.Tensor:
        c = torch.nan_to_num(power_per_time, nan=0.0, posinf=1.0e6, neginf=0.0).mean()

        if epoch < self.warmup_epochs:
            return self.warmup_weight * c

        lam = torch.as_tensor(self.lam, device=power_per_time.device, dtype=power_per_time.dtype)
        mu = torch.as_tensor(self.mu, device=power_per_time.device, dtype=power_per_time.dtype)
        return lam * c + 0.5 * mu * c * c

    def update(self, violation: float, epoch: int):
        if epoch < self.warmup_epochs:
            return
        if not np.isfinite(violation):
            return

        v = max(0.0, float(violation))
        if self.violation_clip > 0.0:
            v = min(v, self.violation_clip)

        self.lam = max(self.lam + self.mu * v, 0.0)

        if self.update_every > 0 and (epoch % self.update_every == 0):
            self.mu = min(self.mu * self.mu_growth, self.mu_max)

    def state_dict(self) -> Dict[str, float]:
        return {
            "lam": float(self.lam),
            "mu": float(self.mu),
            "mu_growth": float(self.mu_growth),
            "mu_max": float(self.mu_max),
            "update_every": int(self.update_every),
            "warmup_epochs": int(self.warmup_epochs),
            "warmup_weight": float(self.warmup_weight),
            "violation_clip": float(self.violation_clip),
        }

    def load_state_dict(self, state: Dict[str, float]):
        self.lam = float(state.get("lam", self.lam))
        self.mu = float(state.get("mu", self.mu))
        self.mu_growth = float(state.get("mu_growth", self.mu_growth))
        self.mu_max = float(state.get("mu_max", self.mu_max))
        self.update_every = int(state.get("update_every", self.update_every))
        self.warmup_epochs = int(state.get("warmup_epochs", self.warmup_epochs))
        self.warmup_weight = float(state.get("warmup_weight", self.warmup_weight))
        self.violation_clip = float(state.get("violation_clip", self.violation_clip))
