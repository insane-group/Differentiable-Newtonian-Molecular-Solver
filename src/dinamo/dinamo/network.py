"""Trajectory network with time/IC encoders and an ISRU MLP."""

import torch
import torch.nn as nn

from .ansatz import position
from .config import MDConfig


class ISRUActivation(nn.Module):
    """Inverse square root unit: x / sqrt(1 + alpha*x^2)."""

    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt(1 + self.alpha * x * x)


class TrajectoryNetwork(nn.Module):
    """Predict g(t) and assemble r(t) with the configured ansatz."""

    def __init__(self, config: MDConfig):
        super().__init__()
        self.config = config

        def make_encoder(in_dim: int, n_layers: int) -> nn.Sequential:
            n_layers = max(1, int(n_layers))
            layers = [nn.Linear(in_dim, config.hidden_dim), ISRUActivation()]
            for _ in range(n_layers - 1):
                layers.extend(
                    [nn.Linear(config.hidden_dim, config.hidden_dim), ISRUActivation()]
                )
            return nn.Sequential(*layers)

        self.time_encoder = make_encoder(1, config.time_encoder_layers)
        self.ic_encoder = make_encoder(config.n_atoms * 6, config.ic_encoder_layers)

        layers = [nn.Linear(config.hidden_dim * 2, config.hidden_dim), ISRUActivation()]
        for _ in range(config.n_hidden_layers - 1):
            layers.extend(
                [nn.Linear(config.hidden_dim, config.hidden_dim), ISRUActivation()]
            )
        layers.append(nn.Linear(config.hidden_dim, config.n_atoms * 3))
        self.mlp = nn.Sequential(*layers)

        # Normalize the time encoder input by T_final.
        self.register_buffer("time_scale", torch.ones(1))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=0.3)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Start close to the analytic baseline.
        nn.init.normal_(self.mlp[-1].weight, std=0.01)

    def set_normalization(self, time_scale: float):
        self.time_scale.fill_(time_scale)

    def forward(
        self,
        t: torch.Tensor,
        r0: torch.Tensor,
        v0: torch.Tensor,
        a0: torch.Tensor,
    ):
        """Return (r, g) for scalar or batched times and initial states."""
        if t.dim() == 0:
            t = t.view(1, 1)
        elif t.dim() == 1:
            t = t.unsqueeze(-1)
        batch_size = t.shape[0]

        if r0.dim() == 2:
            r0 = r0.unsqueeze(0).expand(batch_size, -1, -1)
            v0 = v0.unsqueeze(0).expand(batch_size, -1, -1)
            a0 = a0.unsqueeze(0).expand(batch_size, -1, -1)

        t_features = self.time_encoder(t / self.time_scale)
        ic = torch.cat(
            [r0.reshape(batch_size, -1), v0.reshape(batch_size, -1)], dim=-1
        )
        ic_features = self.ic_encoder(ic)

        features = torch.cat([t_features, ic_features], dim=-1)
        g = self.mlp(features).reshape(batch_size, self.config.n_atoms, 3)

        r = position(
            self.config.ansatz_mode,
            t.unsqueeze(-1),  # [B, 1, 1]
            self.config.T_final,
            self.config.ansatz_warp_tau,
            r0,
            v0,
            a0,
            g,
        )
        return r, g
