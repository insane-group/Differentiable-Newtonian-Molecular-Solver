"""Single-file DINaMo build.

Usage:
    python dinamo_single.py --ic_dump lammps/post_nvt.dump --meta lammps/mdmeta.txt \
        --config configs/base.json --output_dir results/base
"""

from dataclasses import dataclass
from typing import Optional, Tuple
from typing import Dict, Tuple
import torch
from torch.func import jvp, vmap
import torch.nn as nn
from typing import Optional
from typing import Dict
import numpy as np
from typing import Dict, Optional, Tuple
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
import argparse


# ==========================================================================
# DINaMo run configuration.
# ==========================================================================

@dataclass
class MDConfig:
    # ---- physical system ----
    n_atoms: int
    box_length: float
    cutoff: float  # in units of sigma
    mass: float = 1.0
    epsilon: float = 1.0
    sigma: float = 1.0
    dt: float = 0.0005
    temperature: Optional[float] = None
    T_final: float = 0.12
    dump_stride: int = 1
    nve_steps: Optional[int] = None
    # Evaluation settings from mdmeta (not used in training).
    rdf_bins: int = 80
    rdf_rmax: Optional[float] = None

    # ---- force law used by the residuals ----
    shift_potential: bool = False
    # Linear force shift matching LAMMPS lj/smooth/linear.
    force_shift: bool = True
    lj_float64: bool = False
    # cutoff_mode:
    #   "hard":           mask at r_c; with force_shift=True this is the
    #                     default force law
    #   "smooth_shifted": C^2 switch on V(r) - V(r_c) over [r_c - skin, r_c]
    #   "smooth_raw":     C^2 switch on raw V(r); control experiment only
    cutoff_mode: str = "hard"
    cutoff_skin_sigma: float = 0.15

    # ---- trajectory ansatz ----
    #   "a0":             r0 + t v0 + t^2 a0 / 2 + T^2 s^3 g
    #   "noa0":           r0 + t v0 + T^2 s^2 g
    #   "warp_ballistic": r0 + tau tanh(t/tau) v0 + t^2 g
    ansatz_mode: str = "a0"
    ansatz_warp_tau: float = 0.12

    # ---- network ----
    hidden_dim: int = 256
    n_hidden_layers: int = 3
    time_encoder_layers: int = 1
    ic_encoder_layers: int = 1

    # ---- optimizer and learning-rate schedule ----
    optimizer_name: str = "adam"  # "adam" | "soap"
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    n_epochs: int = 10_000
    # Cosine decay with an optional late restart.
    lr_eta_min: float = 1.0e-6
    lr_late_restart_enable: bool = False
    lr_late_restart_frac: float = 0.85
    lr_late_restart_lr: float = 2.0e-4
    # Per-module learning-rate multipliers.
    encoder_lr_mult: float = 1.0
    mlp_lr_mult: float = 1.0

    # SOAP options.
    soap_betas: Tuple[float, float] = (0.95, 0.95)
    soap_shampoo_beta: float = -1.0
    soap_eps: float = 1e-8
    soap_precondition_frequency: int = 50
    soap_max_precond_dim: int = 512
    soap_merge_dims: bool = False
    soap_precondition_1d: bool = False
    soap_normalize_grads: bool = False
    soap_correct_bias: bool = True

    # ---- residual weights ----
    # Fixed weights keep Newton as the primary residual.
    newton_max: float = 1.0
    newton_ramp_epochs: int = 0  # optional Newton warmup
    momentum_w: float = 0.02
    energy_w: float = 0.02  # ramps in over 150 epochs
    # Soft dE/dt term (disabled when AL is used).
    power_w: float = 0.0
    power_start_frac: float = 0.35
    power_ramp_frac: float = 0.20

    # ---- residual normalization ----
    # Optional force-scale normalization of the Newton residual.
    normalize_newton_by_force: bool = False
    newton_force_scale_floor: float = 1.0
    causal_normalize_driver: bool = True

    # Per-atom energy drift scale s_E.
    normalize_energy_by_scale: bool = True
    energy_conservation_scale: float = 0.1

    # Power scale s_E/T; use T_final when power_time_scale <= 0.
    normalize_power_by_scale: bool = True
    power_time_scale: float = 0.0
    power_scale_floor: float = 1.0e-8

    # ---- augmented-Lagrangian energy-rate constraint ----
    use_power_aug_lagrangian: bool = True
    power_al_lambda_init: float = 0.0
    power_al_mu_init: float = 0.005
    power_al_mu_growth: float = 1.03
    power_al_mu_max: float = 1.0e5
    power_al_update_every: int = 400
    power_al_warmup_epochs: int = 3000
    power_al_warmup_weight: float = 0.02
    power_al_violation_clip: float = 1.0

    # ---- causal weighting ----
    use_causal_training: bool = True
    causal_epsilon: float = 0.1
    causal_anneal_enable: bool = True
    causal_tail_frac: float = 0.25
    causal_tail_ratio_high: float = 1.5
    causal_epsilon_decay: float = 0.92
    causal_epsilon_growth: float = 1.01
    causal_epsilon_min: float = 5e-3
    causal_epsilon_max: float = 1e-1
    # Causal driver mix: Newton / energy / power = 0.97 / 0.02 / 0.01.
    causal_energy_mix: float = 0.02
    causal_power_mix: float = 0.01

    # ---- tail emphasis ----
    tail_loss_frac: float = 0.20
    tail_start_frac: float = 0.65
    tail_ramp_frac: float = 0.10
    tail_energy_w: float = 0.05
    tail_newton_w: float = 0.20

    # ---- top-k residual mining ----
    use_topk_timepoints: bool = True
    topk_frac: float = 0.20
    topk_min_k: int = 16
    topk_after_causal: bool = True
    topk_start_frac: float = 0.85
    topk_mode: str = "time_atom"  # "time_atom" | "time"

    # ---- collocation ----
    # Jitter and scrambling apply only off the fixed MD grid.
    n_time_points: int = 241
    collocation_on_md_grid: bool = True
    collocation_jitter_frac: float = 0.0
    collocation_scramble: bool = False
    collocation_include_endpoints: bool = True

    # ---- diagnostics ----
    diagnostics_every: int = 25
    diagnostics_dir: str = "./results/diagnostics"



# ==========================================================================
# Trajectory ansatz and time derivatives.
# ==========================================================================

_ALIASES = {
    "noa0": "noa0",
    "no_a0": "noa0",
    "r0v0": "noa0",
    "a0": "a0",
    "hard_a0": "a0",
    "hard-a0": "a0",
    "warp_ballistic": "warp_ballistic",
    "warped_ballistic": "warp_ballistic",
    "tanh_ballistic": "warp_ballistic",
}


def canonical_mode(mode: str) -> str:
    key = str(mode).lower()
    if key not in _ALIASES:
        raise ValueError(
            f"Unknown ansatz_mode={mode!r}. Use 'noa0', 'a0', or 'warp_ballistic'."
        )
    return _ALIASES[key]


def _warp(t: torch.Tensor, tau: float):
    """Return w(t) = tau tanh(t/tau) and its first two derivatives."""
    th = torch.tanh(t / tau)
    w = tau * th
    wp = 1.0 - th ** 2  # sech^2(t/tau)
    wpp = -(2.0 / tau) * th * wp
    return w, wp, wpp


def position(
    mode: str,
    t: torch.Tensor,  # [B, 1, 1]
    T: float,
    tau: float,
    r0: torch.Tensor,  # [B, N, 3]
    v0: torch.Tensor,
    a0: torch.Tensor,
    g: torch.Tensor,
) -> torch.Tensor:
    """r(t) for the chosen ansatz."""
    mode = canonical_mode(mode)
    T = max(float(T), 1e-12)
    s = t / T

    if mode == "noa0":
        # Enforce r(0)=r0 and v(0)=v0.
        return r0 + t * v0 + (T ** 2) * (s ** 2) * g

    if mode == "warp_ballistic":
        # Bounded ballistic baseline; a(0) is not fixed.
        tau = max(float(tau), 1e-12)
        w, _, _ = _warp(t, tau)
        return r0 + w * v0 + (t ** 2) * g

    # Second-order baseline with r(0), v(0), and a(0) fixed.
    return r0 + t * v0 + 0.5 * (t ** 2) * a0 + (T ** 2) * (s ** 3) * g


def velocity_acceleration(
    mode: str,
    t: torch.Tensor,  # [B, 1, 1]
    T: float,
    tau: float,
    v0: torch.Tensor,  # [B, N, 3]
    a0: torch.Tensor,
    g: torch.Tensor,
    dg: torch.Tensor,
    d2g: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Return v, a, and the acceleration terms used in diagnostics."""
    mode = canonical_mode(mode)
    T = max(float(T), 1e-12)
    s = t / T

    if mode == "noa0":
        v = v0 + 2.0 * T * s * g + (T ** 2) * (s ** 2) * dg
        terms = {
            "leading": torch.zeros_like(a0),
            "g": 2.0 * g,
            "dg": 4.0 * T * s * dg,
            "d2g": (T ** 2) * (s ** 2) * d2g,
        }

    elif mode == "warp_ballistic":
        tau = max(float(tau), 1e-12)
        _, wp, wpp = _warp(t, tau)
        v = wp * v0 + 2.0 * t * g + (t ** 2) * dg
        terms = {
            "leading": wpp * v0,
            "g": 2.0 * g,
            "dg": 4.0 * t * dg,
            "d2g": (t ** 2) * d2g,
        }

    else:  # "a0"
        v = v0 + t * a0 + 3.0 * T * (s ** 2) * g + (T ** 2) * (s ** 3) * dg
        terms = {
            "leading": a0,
            "g": 6.0 * s * g,
            "dg": 6.0 * T * (s ** 2) * dg,
            "d2g": (T ** 2) * (s ** 3) * d2g,
        }

    a = terms["leading"] + terms["g"] + terms["dg"] + terms["d2g"]
    return v, a, terms



# ==========================================================================
# Time derivatives of g using forward-mode AD.
# ==========================================================================

def g_time_derivatives(
    network,
    t: torch.Tensor,  # [B]
    r0: torch.Tensor,  # [B, N, 3], already expanded per sample
    v0: torch.Tensor,
    a0: torch.Tensor,
    chunk: int = 0,
):
    """Return (dg/dt, d2g/dt2), each [B, N, 3]."""
    B = int(t.shape[0])
    n_atoms = int(r0.shape[1])
    if chunk <= 0:
        chunk = 2000 if t.is_cuda else 20

    def g_flat(t1, r0_1, v0_1, a0_1):
        _, g = network(t1, r0_1, v0_1, a0_1)
        return g.reshape(-1)

    def dg_single(t1, r0_1, v0_1, a0_1):
        tangent = torch.ones_like(t1)
        _, out = jvp(lambda tt: g_flat(tt, r0_1, v0_1, a0_1), (t1,), (tangent,))
        return out

    def d2g_single(t1, r0_1, v0_1, a0_1):
        tangent = torch.ones_like(t1)
        _, out = jvp(lambda tt: dg_single(tt, r0_1, v0_1, a0_1), (t1,), (tangent,))
        return out

    dg_list, d2g_list = [], []
    for s in range(0, B, chunk):
        sl = slice(s, s + chunk)
        dg_list.append(vmap(dg_single)(t[sl], r0[sl], v0[sl], a0[sl]))
        d2g_list.append(vmap(d2g_single)(t[sl], r0[sl], v0[sl], a0[sl]))

    dg = torch.cat(dg_list, dim=0).view(B, n_atoms, 3)
    d2g = torch.cat(d2g_list, dim=0).view(B, n_atoms, 3)
    return dg, d2g



# ==========================================================================
# Trajectory network.
# ==========================================================================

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



# ==========================================================================
# Lennard-Jones force law and physics residuals.
# ==========================================================================

class EfficientPhysicsLoss(nn.Module):
    """Physics losses for the position-only trajectory model."""

    def __init__(self, config: MDConfig):
        super().__init__()
        self.config = config
        self.force_shift = bool(config.force_shift)
        self.lj_float64 = bool(config.lj_float64)
        self.mass = config.mass
        self.epsilon = config.epsilon
        self.sigma = config.sigma
        self.box_length = config.box_length
        self.cutoff = config.cutoff * config.sigma

        self.shift_potential = bool(config.shift_potential)
        r_cut = float(self.cutoff)
        self.V_shift = (
            4 * self.epsilon * ((self.sigma / r_cut) ** 12 - (self.sigma / r_cut) ** 6)
            if self.shift_potential
            else 0.0
        )

        # Raw potential and force at r_c for the force shift.
        self.rc = float(r_cut)
        x = float(self.sigma) / self.rc
        x6 = x ** 6
        x12 = x6 ** 2
        self.V_rc = 4.0 * float(self.epsilon) * (x12 - x6) - float(self.V_shift)
        self.F_rc = 24.0 * float(self.epsilon) / self.rc * (2.0 * x12 - x6)

        # Reuse self-pair masks across calls.
        n = config.n_atoms
        self.register_buffer("_eye_N4d", torch.eye(n).view(1, n, n, 1))
        self.register_buffer("_eye_N3d", torch.eye(n).view(1, n, n))

    def minimum_image(self, dr: torch.Tensor) -> torch.Tensor:
        # Minimum image in a cubic box.
        return dr - self.box_length * torch.round(dr / self.box_length)

    def compute_lj_forces(self, r: torch.Tensor) -> torch.Tensor:
        dtype_in = r.dtype
        if self.lj_float64 and dtype_in != torch.float64:
            r = r.to(torch.float64)

        r_i = r.unsqueeze(2)
        r_j = r.unsqueeze(1)
        dr = self.minimum_image(r_i - r_j)

        r_sq = torch.sum(dr ** 2, dim=-1, keepdim=True)
        # Guard self-distances before masking the diagonal.
        eye = self._eye_N4d.to(dtype=r.dtype)
        r_sq = r_sq + eye
        r_mag = torch.sqrt(r_sq)

        mask = (r_mag < self.cutoff).float() * (1.0 - eye)
        sigma_over_r_sq = (self.sigma ** 2) / r_sq
        sigma_over_r_6 = sigma_over_r_sq ** 3
        sigma_over_r_12 = sigma_over_r_6 ** 2
        F_mag_raw = 24 * self.epsilon / r_mag * (2 * sigma_over_r_12 - sigma_over_r_6)
        F_mag = (F_mag_raw - self.F_rc) if self.force_shift else F_mag_raw
        F_mag = F_mag * mask
        F_vec = F_mag * dr / (r_mag + 1e-10)
        F = torch.sum(F_vec, dim=2)

        if self.lj_float64 and dtype_in != torch.float64:
            F = F.to(dtype_in)
        return F

    def compute_lj_potential(self, r: torch.Tensor) -> torch.Tensor:
        dtype_in = r.dtype
        if self.lj_float64 and dtype_in != torch.float64:
            r = r.to(torch.float64)

        r_i = r.unsqueeze(2)
        r_j = r.unsqueeze(1)
        dr = self.minimum_image(r_j - r_i)
        r_sq = torch.sum(dr ** 2, dim=-1)
        # Guard self-distances before masking.
        eye = self._eye_N3d.to(dtype=r.dtype)
        r_sq = r_sq + eye
        r_mag = torch.sqrt(r_sq)
        mask = (r_mag < self.cutoff).float() * (1.0 - eye)

        sigma_over_r = self.sigma / r_mag
        V_raw = 4 * self.epsilon * (sigma_over_r ** 12 - sigma_over_r ** 6) - self.V_shift
        if self.force_shift:
            # Force-shifted pair energy.
            V = V_raw - self.V_rc + (r_mag - self.rc) * self.F_rc
        else:
            V = V_raw
        V = V * mask
        V_total = torch.sum(V, dim=(1, 2)) / 2.0

        if self.lj_float64 and dtype_in != torch.float64:
            V_total = V_total.to(dtype_in)
        return V_total

    def forward(
        self,
        t: torch.Tensor,
        network,
        r0: torch.Tensor,
        v0: torch.Tensor,
        a0: torch.Tensor,
        return_diagnostics: bool = False,
        return_per_time: bool = False,
        return_components: bool = False,
    ):
        """Evaluate physics residuals at the collocation times."""
        if t.dim() != 1:
            t = t.view(-1)
        B = t.shape[0]
        t = t.detach().clone()

        # Expand the initial state across collocation times.
        if r0.dim() == 2:
            r0B = r0.unsqueeze(0).expand(B, -1, -1)
            v0B = v0.unsqueeze(0).expand(B, -1, -1)
        else:
            r0B, v0B = r0, v0
        a0B = a0.unsqueeze(0).expand(B, -1, -1) if a0.dim() == 2 else a0

        r, g_r = network(t, r0B, v0B, a0B)
        dgr_dt, d2gr_dt2 = g_time_derivatives(network, t, r0B, v0B, a0B)

        t_exp = t.view(B, 1, 1)
        v, d2r_dt2, accel_terms = velocity_acceleration(
            self.config.ansatz_mode,
            t_exp,
            self.config.T_final,
            self.config.ansatz_warp_tau,
            v0B,
            a0B,
            g_r,
            dgr_dt,
            d2gr_dt2,
        )

        F = self.compute_lj_forces(r)

        # ---- pair-distance diagnostics ----
        n_atoms = int(self.config.n_atoms)
        ri = r.unsqueeze(2)
        rj = r.unsqueeze(1)
        drp = self.minimum_image(rj - ri)
        r2 = (drp ** 2).sum(dim=-1)
        # Exclude self-pairs from distance diagnostics.
        eye3d = self._eye_N3d.to(dtype=r2.dtype)
        r2 = r2 + eye3d * 1e9
        rij = torch.sqrt(r2)

        nn_dist_per_atom = rij.min(dim=2).values
        min_pair_dist_per_time = nn_dist_per_atom.min(dim=1).values
        near_rc = ((rij > 0.95 * self.cutoff) & (rij < self.cutoff)).to(r2.dtype)
        frac_pairs_near_rc_per_time = near_rc.sum(dim=(1, 2)) / float(
            n_atoms * (n_atoms - 1)
        )
        close = (rij < (0.90 * float(self.sigma))).to(r2.dtype)
        frac_pairs_close_per_time = close.sum(dim=(1, 2)) / float(
            n_atoms * (n_atoms - 1)
        )

        # ---- Newton residual ----
        newton_res = self.mass * d2r_dt2 - F
        newton_per_time_raw = (newton_res ** 2).mean(dim=(1, 2))  # [B]
        newton_time_atom_raw = (newton_res ** 2).mean(dim=-1)  # [B, N]

        # Optional local force-scale normalization.
        if self.config.normalize_newton_by_force:
            F_scale = torch.clamp(
                F.detach().pow(2).mean(dim=(1, 2)),
                min=float(self.config.newton_force_scale_floor),
            )
        else:
            F_scale = torch.ones_like(newton_per_time_raw)

        newton_per_time = newton_per_time_raw / F_scale
        newton_time_atom = newton_time_atom_raw / F_scale.view(-1, 1)
        L_newton = newton_per_time.mean()
        newton_rms_per_time = torch.sqrt(torch.clamp(newton_per_time_raw, min=1e-30))
        newton_normalized_rms_per_time = torch.sqrt(
            torch.clamp(newton_per_time, min=1e-30)
        )

        force_over_m = F / float(self.mass)
        accel_rms_per_time = torch.sqrt(torch.mean(d2r_dt2 ** 2, dim=(1, 2)) + 1e-30)
        force_over_m_rms_per_time = torch.sqrt(
            torch.mean(force_over_m ** 2, dim=(1, 2)) + 1e-30
        )
        accel_force_rmse_per_time = torch.sqrt(
            torch.mean((d2r_dt2 - force_over_m) ** 2, dim=(1, 2)) + 1e-30
        )
        accel_force_rel_mismatch_per_time = accel_force_rmse_per_time / (
            force_over_m_rms_per_time + 1e-12
        )

        # ---- energy rate ----
        # Normalize power by s_E/T.
        if self.config.normalize_power_by_scale:
            e_scale = float(self.config.energy_conservation_scale)
            t_scale = float(self.config.power_time_scale)
            if t_scale <= 0.0:
                t_scale = max(float(self.config.T_final), 1.0e-12)
            p_scale = max(
                e_scale / max(t_scale, 1.0e-12),
                float(self.config.power_scale_floor),
            )
        else:
            p_scale = 1.0
        power_scale = torch.as_tensor(p_scale, device=r.device, dtype=r.dtype)

        # dE/dt = sum_i v_i · (m a_i - F_i).
        dE_dt = (self.mass * d2r_dt2 * v).sum(dim=(1, 2)) - (F * v).sum(dim=(1, 2))
        dE_dt = dE_dt / float(self.config.n_atoms)

        power_per_time_raw = dE_dt ** 2
        if self.config.normalize_power_by_scale:
            power_per_time = (dE_dt / power_scale) ** 2
        else:
            power_per_time = power_per_time_raw
        L_power = power_per_time.mean()
        power_total_per_time = power_per_time_raw

        # ---- momentum conservation ----
        p0_total = torch.sum(v0 * self.mass, dim=0) if v0.dim() == 2 else torch.sum(
            v0B[0] * self.mass, dim=0
        )
        p_total = torch.sum(v * self.mass, dim=1)
        momentum_per_time = ((p_total - p0_total.unsqueeze(0)) ** 2).mean(dim=1)
        L_momentum = momentum_per_time.mean()

        # ---- energy level ----
        KE = 0.5 * self.mass * torch.sum(v ** 2, dim=(1, 2))
        PE = self.compute_lj_potential(r)
        E_total = KE + PE

        v0_ref = v0 if v0.dim() == 2 else v0B[0]
        r0_ref = r0 if r0.dim() == 2 else r0B[0]
        KE0 = 0.5 * self.mass * torch.sum(v0_ref ** 2)
        PE0 = self.compute_lj_potential(r0_ref.unsqueeze(0)).squeeze()
        E0 = KE0 + PE0

        energy_per_time_raw = (E_total - E0) ** 2
        if self.config.normalize_energy_by_scale:
            E_scale = torch.as_tensor(
                max(float(self.config.energy_conservation_scale), 1.0e-12),
                device=E_total.device,
                dtype=E_total.dtype,
            )
            dE_per_atom = (E_total - E0) / float(self.config.n_atoms)
            energy_per_time = (dE_per_atom / E_scale) ** 2
        else:
            E_scale = torch.ones((), device=E_total.device, dtype=E_total.dtype)
            energy_per_time = energy_per_time_raw
        L_energy = energy_per_time.mean()

        # ---- output ----
        losses = {
            "newton": L_newton,
            "momentum": L_momentum,
            "energy": L_energy,
            "power": L_power,
        }

        if return_components or return_per_time:
            # Per-time diagnostics.
            losses["newton_force_scale"] = F_scale
            losses["energy_per_time_raw"] = energy_per_time_raw
            losses["energy_scale"] = E_scale
            losses["power_per_time_raw"] = power_per_time_raw
            losses["power_scale"] = power_scale
            losses["power_total_per_time"] = power_total_per_time
            losses["nn_dist_per_atom"] = nn_dist_per_atom
            losses["min_pair_dist_per_time"] = min_pair_dist_per_time
            losses["frac_pairs_near_rc_per_time"] = frac_pairs_near_rc_per_time
            losses["frac_pairs_close_per_time"] = frac_pairs_close_per_time
            losses["KE_per_time"] = KE
            losses["PE_per_time"] = PE
            losses["E_per_time"] = E_total

        if return_components:
            losses["r"] = r
            losses["v"] = v
            losses["g_r"] = g_r
            losses["dgr_dt"] = dgr_dt
            losses["d2gr_dt2"] = d2gr_dt2
            # Keep the legacy a0_accel_term key for plotting compatibility.
            losses["a0_accel_term"] = accel_terms["leading"]
            losses["g_accel_term"] = accel_terms["g"]
            losses["dg_accel_term"] = accel_terms["dg"]
            losses["d2g_accel_term"] = accel_terms["d2g"]
            losses["dr_dt"] = v
            losses["d2r_dt2"] = d2r_dt2
            losses["force_over_m"] = force_over_m
            losses["F"] = F
            losses["newton_res"] = newton_res
            losses["newton_time_atom"] = newton_time_atom
            losses["newton_time_atom_raw"] = newton_time_atom_raw
            losses["dE_dt"] = dE_dt

        if return_per_time:
            losses["newton_per_time"] = newton_per_time
            losses["newton_per_time_raw"] = newton_per_time_raw
            losses["momentum_per_time"] = momentum_per_time
            losses["energy_per_time"] = energy_per_time
            losses["power_per_time"] = power_per_time
            losses["accel_rms_per_time"] = accel_rms_per_time
            losses["force_over_m_rms_per_time"] = force_over_m_rms_per_time
            losses["newton_rms_per_time"] = newton_rms_per_time
            losses["newton_normalized_rms_per_time"] = newton_normalized_rms_per_time
            losses["accel_force_rel_mismatch_per_time"] = accel_force_rel_mismatch_per_time

        if return_diagnostics:
            losses["E0"] = float(E0.detach().cpu())
            losses["E_mean"] = float(E_total.mean().detach().cpu())
            losses["E_std"] = float(E_total.std().detach().cpu())
            losses["KE_mean"] = float(KE.mean().detach().cpu())
            losses["PE_mean"] = float(PE.mean().detach().cpu())
            losses["power_rms"] = float(torch.sqrt(power_per_time.mean()).detach().cpu())
            losses["power_rms_raw"] = float(
                torch.sqrt(power_per_time_raw.mean()).detach().cpu()
            )
            losses["dE_dt_rms"] = float(torch.sqrt((dE_dt ** 2).mean()).detach().cpu())
            losses["min_pair_dist_mean"] = float(
                min_pair_dist_per_time.mean().detach().cpu()
            )
            losses["min_pair_dist_min"] = float(
                min_pair_dist_per_time.min().detach().cpu()
            )
            losses["frac_pairs_near_rc_mean"] = float(
                frac_pairs_near_rc_per_time.mean().detach().cpu()
            )
            losses["frac_pairs_close_mean"] = float(
                frac_pairs_close_per_time.mean().detach().cpu()
            )
            losses["accel_rms_mean"] = float(accel_rms_per_time.mean().detach().cpu())
            losses["force_over_m_rms_mean"] = float(
                force_over_m_rms_per_time.mean().detach().cpu()
            )
            losses["newton_rms_mean"] = float(newton_rms_per_time.mean().detach().cpu())
            losses["newton_normalized_rms_mean"] = float(
                newton_normalized_rms_per_time.mean().detach().cpu()
            )
            losses["accel_force_rel_mismatch_mean"] = float(
                accel_force_rel_mismatch_per_time.mean().detach().cpu()
            )

        return losses


class SmoothedCutoffPhysicsLoss(EfficientPhysicsLoss):
    """C^2-smoothed cutoff variants used for control runs."""

    def __init__(
        self,
        config: MDConfig,
        skin_sigma: Optional[float] = None,
        mode: Optional[str] = None,
    ):
        super().__init__(config)
        self.skin_sigma = float(
            config.cutoff_skin_sigma if skin_sigma is None else skin_sigma
        )
        self.skin = max(self.skin_sigma * float(config.sigma), 1.0e-12)
        self.rc_inner = self.cutoff - self.skin
        self.cutoff_mode = str(config.cutoff_mode if mode is None else mode).lower()
        if self.rc_inner <= 0.0:
            raise ValueError(
                f"cutoff_skin_sigma={self.skin_sigma} is too large for cutoff={self.cutoff}"
            )
        if self.cutoff_mode not in ("smooth_shifted", "smooth_raw"):
            raise ValueError(
                f"SmoothedCutoffPhysicsLoss got mode={self.cutoff_mode!r}; "
                "use 'smooth_shifted' or 'smooth_raw'."
            )

    def _switching_function(self, r_mag: torch.Tensor) -> torch.Tensor:
        x = (r_mag - self.rc_inner) / self.skin
        x = torch.clamp(x, 0.0, 1.0)
        return 1.0 - 10.0 * x ** 3 + 15.0 * x ** 4 - 6.0 * x ** 5

    def _switching_derivative(self, r_mag: torch.Tensor) -> torch.Tensor:
        x = (r_mag - self.rc_inner) / self.skin
        x = torch.clamp(x, 0.0, 1.0)
        dSdx = -30.0 * x ** 2 + 60.0 * x ** 3 - 30.0 * x ** 4
        return dSdx / self.skin

    def _switched_pair_potential(self, V_raw: torch.Tensor) -> torch.Tensor:
        if self.cutoff_mode == "smooth_shifted":
            return V_raw - self.V_rc
        return V_raw

    def compute_lj_forces(self, r: torch.Tensor) -> torch.Tensor:
        dtype_in = r.dtype
        if self.lj_float64 and dtype_in != torch.float64:
            r = r.to(torch.float64)

        r_i = r.unsqueeze(2)
        r_j = r.unsqueeze(1)
        dr = self.minimum_image(r_i - r_j)

        r_sq = torch.sum(dr ** 2, dim=-1, keepdim=True)
        eye = self._eye_N4d.to(dtype=r.dtype)
        r_sq = r_sq + eye  # self-distance guard, see EfficientPhysicsLoss
        r_mag = torch.sqrt(r_sq)

        not_self = 1.0 - eye
        S = self._switching_function(r_mag) * not_self
        dSdr = self._switching_derivative(r_mag) * not_self

        sigma_over_r_sq = (self.sigma ** 2) / r_sq
        sigma_over_r_6 = sigma_over_r_sq ** 3
        sigma_over_r_12 = sigma_over_r_6 ** 2

        F_mag_raw = 24 * self.epsilon / r_mag * (2 * sigma_over_r_12 - sigma_over_r_6)
        V_raw = 4 * self.epsilon * (sigma_over_r_12 - sigma_over_r_6) - self.V_shift
        V_switch = self._switched_pair_potential(V_raw)

        # F_eff = S*F_raw - S'*V_switch.
        effective_mag = S * F_mag_raw - dSdr * V_switch
        F_vec = effective_mag * dr / (r_mag + 1.0e-10)
        F = torch.sum(F_vec, dim=2)

        if self.lj_float64 and dtype_in != torch.float64:
            F = F.to(dtype_in)
        return F

    def compute_lj_potential(self, r: torch.Tensor) -> torch.Tensor:
        dtype_in = r.dtype
        if self.lj_float64 and dtype_in != torch.float64:
            r = r.to(torch.float64)

        r_i = r.unsqueeze(2)
        r_j = r.unsqueeze(1)
        dr = self.minimum_image(r_j - r_i)
        r_sq = torch.sum(dr ** 2, dim=-1)
        eye = self._eye_N3d.to(dtype=r.dtype)
        r_sq = r_sq + eye  # self-distance guard, see EfficientPhysicsLoss
        r_mag = torch.sqrt(r_sq)

        not_self = 1.0 - eye
        S = self._switching_function(r_mag.unsqueeze(-1)).squeeze(-1) * not_self

        sigma_over_r = self.sigma / r_mag
        V_raw = 4 * self.epsilon * (sigma_over_r ** 12 - sigma_over_r ** 6) - self.V_shift
        V_eff = S * self._switched_pair_potential(V_raw)
        V_total = torch.sum(V_eff, dim=(1, 2)) / 2.0

        if self.lj_float64 and dtype_in != torch.float64:
            V_total = V_total.to(dtype_in)
        return V_total


def build_physics_loss(config: MDConfig) -> EfficientPhysicsLoss:
    mode = str(config.cutoff_mode).lower()
    if mode in ("hard", "lj_cut", "cut"):
        return EfficientPhysicsLoss(config)
    if mode in ("smooth_shifted", "smooth_raw"):
        return SmoothedCutoffPhysicsLoss(config)
    raise ValueError(
        f"Unknown cutoff_mode={mode!r}. Use 'hard', 'smooth_shifted', or 'smooth_raw'."
    )



# ==========================================================================
# Causal weighting and the augmented-Lagrangian power constraint.
# ==========================================================================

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



# ==========================================================================
# Collocation grids and summary statistics.
# ==========================================================================

def generate_collocation_points(
    config: MDConfig, epoch: int, device
) -> torch.Tensor:
    T = float(config.T_final)
    dt = float(config.dt)

    if config.collocation_on_md_grid and dt > 0:
        # Fixed MD grid: 0, dt, ..., n_steps*dt.
        n_steps = max(1, int(round(T / dt)))
        T_grid = n_steps * dt
        if abs(T_grid - T) > 1e-8:
            print(
                f"[WARN] snapping collocation horizon from T_final={T} "
                f"to n_steps*dt={T_grid} using dt={dt}"
            )

        n_points = int(config.n_time_points)
        if n_points >= n_steps + 1:
            return torch.arange(
                n_steps + 1, device=device, dtype=torch.float32
            ) * dt

        idx = (
            torch.linspace(0, n_steps, n_points, device=device, dtype=torch.float32)
            .round()
            .long()
            .unique(sorted=True)
        )
        return idx.to(torch.float32) * dt

    # Randomized Halton grid for ablations.
    def halton(index, base=2):
        result = 0.0
        f = 1.0 / base
        i = index
        while i > 0:
            result += f * (i % base)
            i //= base
            f /= base
        return result

    n_points = int(config.n_time_points)
    start = epoch * n_points if config.collocation_scramble else 0
    pts = (
        torch.tensor(
            [halton(start + i + 1) for i in range(n_points)],
            dtype=torch.float32,
            device=device,
        )
        * T
    )
    if config.collocation_include_endpoints and n_points >= 2:
        pts[0] = 0.0
        pts[-1] = T

    if dt > 0 and config.collocation_jitter_frac > 0:
        jitter = (torch.rand_like(pts) - 0.5) * (config.collocation_jitter_frac * dt)
        if config.collocation_include_endpoints and n_points >= 2:
            jitter[0] = 0.0
            jitter[-1] = 0.0
        pts = torch.clamp(pts + jitter, 0.0, T)

    pts, _ = torch.sort(pts)
    return pts


def summarize_collocation(t: torch.Tensor, dt: float, T_final: float) -> dict:
    """Summarize spacing and MD-grid alignment."""
    tt = t.detach().cpu().numpy()
    tt_sorted = np.sort(tt)
    gaps = np.diff(tt_sorted) if len(tt_sorted) > 1 else np.array([0.0])
    if dt > 0:
        k = tt / dt
        dist = np.abs(k - np.round(k)) * dt
        dist_mean = float(dist.mean())
        dist_max = float(dist.max())
    else:
        dist_mean = float("nan")
        dist_max = float("nan")
    return {
        "t_min": float(tt_sorted[0]) if len(tt_sorted) else None,
        "t_max": float(tt_sorted[-1]) if len(tt_sorted) else None,
        "t_mean": float(tt_sorted.mean()) if len(tt_sorted) else None,
        "max_gap": float(gaps.max()) if len(gaps) else 0.0,
        "min_gap": float(gaps.min()) if len(gaps) else 0.0,
        "grid_dist_mean": dist_mean,
        "grid_dist_max": dist_max,
        "includes_0": bool(np.any(np.isclose(tt_sorted, 0.0))),
        "includes_T": bool(np.any(np.isclose(tt_sorted, T_final))),
    }



# ==========================================================================
# LAMMPS metadata and initial-condition loading.
# ==========================================================================

def read_mdmeta(path: str) -> Dict[str, str]:
    meta: Dict[str, str] = {}
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            meta[k.strip()] = v.strip()
    return meta


def _get_float(meta, k, default):
    try:
        return float(meta.get(k, default))
    except Exception:
        return default


def _get_int(meta, k, default):
    try:
        return int(float(meta.get(k, default)))
    except Exception:
        return default


def _get_bool01(meta, k, default=False):
    v = meta.get(k, None)
    if v is None:
        return default
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    return default


def load_lammps_dump_last_frame(path: str):
    """Read the last complete frame, sorted by atom id."""
    last_cols, last_rows, last_box = None, None, None
    with open(path, "r") as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("ITEM: TIMESTEP"):
            i += 2
            if i >= len(lines):
                break
            if not lines[i].startswith("ITEM: NUMBER OF ATOMS"):
                i += 1
                continue
            n_atoms = int(lines[i + 1].strip())
            i += 2
            if lines[i].startswith("ITEM: BOX BOUNDS"):
                bounds = []
                for j in range(3):
                    lo, hi = map(float, lines[i + 1 + j].split()[:2])
                    bounds.append((lo, hi))
                last_box = bounds
                i += 4
            if not lines[i].startswith("ITEM: ATOMS"):
                continue
            colnames = lines[i].split()[2:]
            i += 1
            rows = []
            for _ in range(n_atoms):
                rows.append(lines[i].split())
                i += 1
            last_cols, last_rows = colnames, rows
        else:
            i += 1
    if last_cols is None or last_rows is None:
        raise ValueError(f"No complete frame found in dump: {path}")

    col_index = {c: k for k, c in enumerate(last_cols)}
    if "id" not in col_index:
        raise ValueError(f"Dump must include 'id'. Found: {last_cols}")
    ids = torch.tensor([int(r[col_index["id"]]) for r in last_rows], dtype=torch.long)
    order = torch.argsort(ids)
    cols = {}
    for c, idx in col_index.items():
        if c in ("id", "type"):
            cols[c] = torch.tensor([int(r[idx]) for r in last_rows], dtype=torch.long)[order]
        else:
            cols[c] = torch.tensor(
                [float(r[idx]) for r in last_rows], dtype=torch.float32
            )[order]
    box_length = None
    if last_box is not None:
        box_length = float(last_box[0][1] - last_box[0][0])
    return cols, box_length


def load_ic_and_config(
    ic_dump_path: str, mdmeta_path: str, overrides: Optional[dict] = None
) -> Tuple[MDConfig, torch.Tensor, torch.Tensor]:
    """Build (config, r0, v0) from the post-NVT state and metadata."""
    meta = read_mdmeta(mdmeta_path)
    cols, L_from_dump = load_lammps_dump_last_frame(ic_dump_path)
    for k in ("x", "y", "z", "vx", "vy", "vz"):
        if k not in cols:
            raise ValueError(f"IC dump missing column '{k}'. Present: {list(cols.keys())}")
    r0 = torch.stack([cols["x"], cols["y"], cols["z"]], dim=1).to(torch.float32)
    v0 = torch.stack([cols["vx"], cols["vy"], cols["vz"]], dim=1).to(torch.float32)

    L = _get_float(meta, "box_length", L_from_dump if L_from_dump is not None else 0.0)
    if L <= 0:
        raise ValueError("Box length missing from dump and mdmeta.txt")
    r0 = torch.remainder(r0, L)  # wrap into the primary box image

    cfg = MDConfig(
        n_atoms=int(r0.shape[0]),
        box_length=L,
        cutoff=_get_float(meta, "cutoff", 2.5),
        mass=_get_float(meta, "mass", 1.0),
        epsilon=_get_float(meta, "epsilon", 1.0),
        sigma=_get_float(meta, "sigma", 1.0),
        shift_potential=_get_bool01(meta, "shift", False),
        dt=_get_float(meta, "timestep", 0.0005),
        temperature=(_get_float(meta, "temperature", 0.0) if "temperature" in meta else None),
        T_final=_get_float(meta, "T_final", 0.02),
        dump_stride=_get_int(meta, "dump_stride", 1),
        nve_steps=_get_int(meta, "nve_steps", 0) or None,
        rdf_bins=_get_int(meta, "rdf_bins", 80),
        rdf_rmax=_get_float(meta, "rdf_rmax", _get_float(meta, "cutoff", 2.5)),
    )

    # Remove centre-of-mass drift.
    v0 = v0 - v0.mean(dim=0, keepdim=True)

    if cfg.nve_steps is not None:
        horizon = cfg.nve_steps * cfg.dt
        if abs(horizon - cfg.T_final) > 1e-8:
            print(f"[WARN] meta mismatch: T_final={cfg.T_final} but nve_steps*dt={horizon}")

    if overrides:
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                print(f"[WARN] override {k!r} is not an MDConfig field; setting it anyway")
            setattr(cfg, k, v)
    return cfg, r0, v0



# ==========================================================================
# Training diagnostics and snapshots.
# ==========================================================================

def param_grad_norm(params) -> float:
    s = 0.0
    for p in params:
        if p.grad is None:
            continue
        s += float(p.grad.detach().pow(2).sum().cpu())
    return math.sqrt(s)


def effective_sample_size(w: torch.Tensor) -> float:
    """Effective sample size of the causal weights."""
    w = w.detach()
    num = float(w.sum().cpu()) ** 2
    den = float((w * w).sum().cpu()) + 1e-12
    return num / den


def append_jsonl(path, rec: dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def save_per_time_snapshot(path, epoch, t_eval, snap, causal_weights, config, cutoff):
    """Save one per-time diagnostic snapshot."""
    np.savez(
        str(path),
        epoch=np.array([epoch], dtype=np.int32),
        t=t_eval.detach().cpu().numpy().astype(np.float32),
        newton_per_time=snap["newton_per_time"].detach().cpu().numpy().astype(np.float32),
        newton_per_time_raw=snap["newton_per_time_raw"].detach().cpu().numpy().astype(np.float32),
        newton_force_scale=snap["newton_force_scale"].detach().cpu().numpy().astype(np.float32),
        momentum_per_time=snap["momentum_per_time"].detach().cpu().numpy().astype(np.float32),
        energy_per_time=snap["energy_per_time"].detach().cpu().numpy().astype(np.float32),
        energy_per_time_raw=snap["energy_per_time_raw"].detach().cpu().numpy().astype(np.float32),
        energy_scale=np.array([float(snap["energy_scale"].detach().cpu())], dtype=np.float32),
        power_per_time=snap["power_per_time"].detach().cpu().numpy().astype(np.float32),
        power_per_time_raw=snap["power_per_time_raw"].detach().cpu().numpy().astype(np.float32),
        power_scale=np.array([float(snap["power_scale"].detach().cpu())], dtype=np.float32),
        min_pair_dist_per_time=snap["min_pair_dist_per_time"].detach().cpu().numpy().astype(np.float32),
        frac_pairs_near_rc_per_time=snap["frac_pairs_near_rc_per_time"].detach().cpu().numpy().astype(np.float32),
        frac_pairs_close_per_time=snap["frac_pairs_close_per_time"].detach().cpu().numpy().astype(np.float32),
        accel_rms_per_time=snap["accel_rms_per_time"].detach().cpu().numpy().astype(np.float32),
        force_over_m_rms_per_time=snap["force_over_m_rms_per_time"].detach().cpu().numpy().astype(np.float32),
        newton_rms_per_time=snap["newton_rms_per_time"].detach().cpu().numpy().astype(np.float32),
        newton_normalized_rms_per_time=snap["newton_normalized_rms_per_time"].detach().cpu().numpy().astype(np.float32),
        accel_force_rel_mismatch_per_time=snap["accel_force_rel_mismatch_per_time"].detach().cpu().numpy().astype(np.float32),
        causal_weights=causal_weights,
        r=snap["r"].detach().cpu().numpy().astype(np.float32),
        v=snap["v"].detach().cpu().numpy().astype(np.float32),
        g_r=snap["g_r"].detach().cpu().numpy().astype(np.float32),
        dgr_dt=snap["dgr_dt"].detach().cpu().numpy().astype(np.float32),
        d2gr_dt2=snap["d2gr_dt2"].detach().cpu().numpy().astype(np.float32),
        a0_accel_term=snap["a0_accel_term"].detach().cpu().numpy().astype(np.float32),
        g_accel_term=snap["g_accel_term"].detach().cpu().numpy().astype(np.float32),
        dg_accel_term=snap["dg_accel_term"].detach().cpu().numpy().astype(np.float32),
        d2g_accel_term=snap["d2g_accel_term"].detach().cpu().numpy().astype(np.float32),
        newton_time_atom=snap["newton_time_atom"].detach().cpu().numpy().astype(np.float32),
        newton_time_atom_raw=snap["newton_time_atom_raw"].detach().cpu().numpy().astype(np.float32),
        nn_dist_per_atom=snap["nn_dist_per_atom"].detach().cpu().numpy().astype(np.float32),
        F=snap["F"].detach().cpu().numpy().astype(np.float32),
        d2r_dt2=snap["d2r_dt2"].detach().cpu().numpy().astype(np.float32),
        newton_res=snap["newton_res"].detach().cpu().numpy().astype(np.float32),
        E_per_time=snap["E_per_time"].detach().cpu().numpy().astype(np.float32),
        power_total_per_time=snap["power_total_per_time"].detach().cpu().numpy().astype(np.float32),
        sigma=np.array([float(config.sigma)], dtype=np.float32),
        cutoff=np.array([float(cutoff)], dtype=np.float32),
        mass=np.array([float(config.mass)], dtype=np.float32),
        causal_epsilon=np.array([float(config.causal_epsilon)], dtype=np.float32),
    )



# ==========================================================================
# DINaMo training loop.
# ==========================================================================

try:
    from soap import SOAP
except ImportError:
    SOAP = None


def build_optimizer(param_groups, config: MDConfig) -> torch.optim.Optimizer:
    name = str(config.optimizer_name).lower()

    if name == "adam":
        return torch.optim.Adam(
            param_groups,
            lr=float(config.learning_rate),
            weight_decay=float(config.weight_decay),
        )

    if name == "soap":
        if SOAP is None:
            raise ImportError(
                "SOAP optimizer requested but `soap` module not found. "
                "Place soap.py alongside this package or install it."
            )
        return SOAP(
            param_groups,
            lr=float(config.learning_rate),
            betas=tuple(config.soap_betas),
            shampoo_beta=float(config.soap_shampoo_beta),
            eps=float(config.soap_eps),
            weight_decay=float(config.weight_decay),
            precondition_frequency=int(config.soap_precondition_frequency),
            max_precond_dim=int(config.soap_max_precond_dim),
            merge_dims=bool(config.soap_merge_dims),
            precondition_1d=bool(config.soap_precondition_1d),
            normalize_grads=bool(config.soap_normalize_grads),
            correct_bias=bool(config.soap_correct_bias),
        )

    raise ValueError(f"Unknown optimizer_name={name!r}. Supported: 'adam', 'soap'.")


class MDPINNTrainer:
    """Physics-only trainer for one molecular initial-value problem."""

    def __init__(
        self,
        config: MDConfig,
        r0: torch.Tensor,
        v0: torch.Tensor,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.config = config
        self.device = device

        self.r0 = r0.to(device)
        self.v0 = v0.to(device)

        self.network = TrajectoryNetwork(config).to(device)
        self.network.set_normalization(time_scale=config.T_final)

        self.physics_loss = build_physics_loss(config).to(device)

        # Initial acceleration from the analytic force.
        with torch.no_grad():
            r0_for_a0 = self.r0.unsqueeze(0) if self.r0.dim() == 2 else self.r0
            a0_full = self.physics_loss.compute_lj_forces(r0_for_a0) / float(config.mass)
            self.a0 = a0_full.squeeze(0) if self.r0.dim() == 2 else a0_full

        self.causal = CausalWeighting(epsilon=config.causal_epsilon)

        self.use_power_aug_lagrangian = bool(config.use_power_aug_lagrangian)
        self.power_constraint = (
            AugmentedLagrangianPower(
                lambda_init=config.power_al_lambda_init,
                mu_init=config.power_al_mu_init,
                mu_growth=config.power_al_mu_growth,
                mu_max=config.power_al_mu_max,
                update_every=config.power_al_update_every,
                warmup_epochs=config.power_al_warmup_epochs,
                warmup_weight=config.power_al_warmup_weight,
                violation_clip=config.power_al_violation_clip,
            )
            if self.use_power_aug_lagrangian
            else None
        )

        self.topk_start_epoch = int(round(config.topk_start_frac * float(config.n_epochs)))

        # Separate LR multipliers for encoders and MLP.
        encoder_params = list(self.network.time_encoder.parameters()) + list(
            self.network.ic_encoder.parameters()
        )
        mlp_params = list(self.network.mlp.parameters())
        param_groups = [
            {"params": encoder_params, "lr": config.learning_rate * config.encoder_lr_mult},
            {"params": mlp_params, "lr": config.learning_rate * config.mlp_lr_mult},
        ]
        self.optimizer = build_optimizer(param_groups, config)

        # Manual schedule keeps per-group LR multipliers intact.
        self.base_lrs = [float(pg["lr"]) for pg in self.optimizer.param_groups]
        self.base_lr_ref = float(config.learning_rate)

        self.diag_dir = Path(config.diagnostics_dir)
        self.diag_dir.mkdir(parents=True, exist_ok=True)
        self.diag_path = self.diag_dir / "train_diagnostics.jsonl"
        self.diagnostics_every = int(config.diagnostics_every)

        self.history = {
            "total_loss": [], "newton": [], "momentum": [],
            "energy": [], "power": [], "power_al": [], "E_mean": [], "E_std": [],
        }
        self.loss_history = {
            "epoch": [], "total": [], "newton": [], "dP": [], "dE": [],
            "power": [], "power_al": [],
        }

    # ------------------------------------------------------------------
    # Learning-rate schedule
    # ------------------------------------------------------------------

    def _set_lr_reference(self, lr_ref: float):
        """Set the optimizer LR while preserving the per-group multipliers."""
        lr_ref = float(lr_ref)
        denom = max(float(self.base_lr_ref), 1.0e-30)
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = lr_ref * (float(base_lr) / denom)

    def _set_learning_rate_for_epoch(self, epoch: int):
        """Apply cosine decay with an optional late restart."""
        n_epochs = max(1, int(self.config.n_epochs))
        base_lr = float(self.config.learning_rate)
        eta_min = float(self.config.lr_eta_min)

        restart_enable = bool(self.config.lr_late_restart_enable)
        restart_frac = max(0.0, min(1.0, float(self.config.lr_late_restart_frac)))
        restart_epoch = min(max(0, int(round(restart_frac * n_epochs))), n_epochs - 1)
        restart_lr = float(self.config.lr_late_restart_lr)

        if restart_enable and epoch >= restart_epoch:
            phase_len = max(1, n_epochs - restart_epoch)
            phase = min(1.0, float(epoch - restart_epoch) / float(phase_len))
            lr = eta_min + 0.5 * (restart_lr - eta_min) * (1.0 + math.cos(math.pi * phase))
            self._set_lr_reference(lr)
            return

        end_epoch = restart_epoch if restart_enable else n_epochs
        phase = min(1.0, float(epoch) / float(max(1, end_epoch)))
        lr = eta_min + 0.5 * (base_lr - eta_min) * (1.0 + math.cos(math.pi * phase))
        self._set_lr_reference(lr)

    # ------------------------------------------------------------------
    # Loss assembly
    # ------------------------------------------------------------------

    def _loss_gates(self, epoch: int) -> Dict[str, float]:
        """Scalar gates on the fixed residual weights."""
        cfg = self.config

        if cfg.newton_ramp_epochs > 0:
            ramp = min(1.0, epoch / max(1, cfg.newton_ramp_epochs))
        else:
            ramp = 1.0
        w_newton = float(cfg.newton_max) * ramp

        # Ramp energy over the first 150 epochs.
        w_E = float(cfg.energy_w) * min(1.0, epoch / 150.0)

        # Delayed soft power term; AL replaces it when enabled.
        start_frac = max(0.0, min(1.0, float(cfg.power_start_frac)))
        ramp_frac = max(0.0, float(cfg.power_ramp_frac))
        start_epoch = int(round(start_frac * float(cfg.n_epochs)))
        ramp_epochs = max(1, int(round(ramp_frac * float(cfg.n_epochs))))
        if epoch < start_epoch:
            power_gate = 0.0
        else:
            power_gate = min(1.0, float(epoch - start_epoch) / float(ramp_epochs))
        w_P = 0.0 if self.use_power_aug_lagrangian else float(cfg.power_w) * power_gate

        return {
            "w_newton": w_newton,
            "w_mom": float(cfg.momentum_w),
            "w_E": w_E,
            "w_P": w_P,
            "power_gate": power_gate,
        }

    def _head_tail_stats(self, x: torch.Tensor) -> Tuple[float, float, float]:
        x = x.detach().view(-1)
        n = int(x.numel())
        if n == 0:
            return float("nan"), float("nan"), float("nan")
        k = max(1, int(math.ceil(float(self.config.causal_tail_frac) * n)))
        head = float(x[:k].mean().detach().cpu())
        tail = float(x[-k:].mean().detach().cpu())
        return head, tail, tail / (head + 1e-12)

    def _causal_driver(self, out: dict) -> torch.Tensor:
        """Build the normalized Newton/energy/power causal driver."""

        def normalized(x: torch.Tensor) -> torch.Tensor:
            x = x.detach()
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0e6, neginf=0.0)
            if self.config.causal_normalize_driver:
                x = x / x.mean().clamp_min(1e-12)
            return x

        mixE = max(0.0, min(1.0, float(self.config.causal_energy_mix)))
        mixP = max(0.0, min(1.0, float(self.config.causal_power_mix)))
        total_mix = min(0.95, mixE + mixP)

        driver = (1.0 - total_mix) * normalized(out["newton_per_time"])
        if mixE > 0.0 and "energy_per_time" in out:
            driver = driver + mixE * normalized(out["energy_per_time"])
        if mixP > 0.0 and "power_per_time" in out:
            driver = driver + mixP * normalized(out["power_per_time"])
        return driver

    def _anneal_causal_epsilon(self, tail_head_ratio: float) -> float:
        """Update causal epsilon from the tail/head residual ratio."""
        eps = float(self.causal.epsilon)
        cfg = self.config
        if np.isfinite(tail_head_ratio) and (tail_head_ratio > cfg.causal_tail_ratio_high):
            eps_next = max(cfg.causal_epsilon_min, eps * cfg.causal_epsilon_decay)
        else:
            eps_next = min(cfg.causal_epsilon_max, eps * cfg.causal_epsilon_growth)
        self.causal.epsilon = float(eps_next)
        return eps_next

    def _topk_term(self, out, per_time_total, per_time_weighted, causal_weights, gates):
        """Return the late-stage top-k residual term and diagnostics."""
        cfg = self.config
        topk_mode = str(cfg.topk_mode).lower()

        if topk_mode == "time_atom" and ("newton_time_atom" in out):
            x = out["newton_time_atom"]
            if cfg.topk_after_causal:
                select_score = (causal_weights.detach().view(-1, 1) * x.detach()).reshape(-1)
                loss_score = (causal_weights.view(-1, 1) * x).reshape(-1)
            else:
                select_score = x.detach().reshape(-1)
                loss_score = x.reshape(-1)
            nX = int(select_score.numel())
            k_sel = max(cfg.topk_min_k, min(nX, int(round(cfg.topk_frac * nX))))
            topk = select_score.topk(k_sel, largest=True, sorted=False)

            L_newton_topk = loss_score[topk.indices].mean()
            loss = per_time_weighted.mean() + gates["w_newton"] * L_newton_topk
            stats = {
                "topk_mode": "time_atom",
                "topk_k": int(k_sel),
                "topk_mean": float(L_newton_topk.detach().cpu()),
                "topk_max": float(topk.values.max().detach().cpu()),
                "topk_ratio": float(L_newton_topk.detach().cpu())
                / (float(loss_score.mean().detach().cpu()) + 1e-12),
            }
            return loss, stats

        nT = int(per_time_weighted.numel())
        k_sel = max(cfg.topk_min_k, min(nT, int(round(cfg.topk_frac * nT))))
        vals_for_select = (
            per_time_weighted.detach() if cfg.topk_after_causal else per_time_total.detach()
        )
        topk_vals, topk_idx = torch.topk(vals_for_select, k=k_sel, largest=True, sorted=False)
        loss = (
            per_time_weighted[topk_idx] if cfg.topk_after_causal else per_time_total[topk_idx]
        ).mean()
        stats = {
            "topk_mode": "time",
            "topk_k": int(k_sel),
            "topk_mean": float(topk_vals.mean().detach().cpu()),
            "topk_max": float(topk_vals.max().detach().cpu()),
            "topk_ratio": float(topk_vals.mean().detach().cpu())
            / (float(per_time_weighted.mean().detach().cpu()) + 1e-12),
        }
        return loss, stats

    def _weighted_loss(self, out, epoch, gates):
        """Assemble the weighted training loss."""
        if self.config.use_causal_training and "newton_per_time" in out:
            per_time_total = (
                gates["w_newton"] * out["newton_per_time"]
                + gates["w_E"] * out["energy_per_time"]
                + gates["w_mom"] * out["momentum_per_time"]
                + gates["w_P"] * out.get("power_per_time", torch.zeros_like(out["newton_per_time"]))
            )

            driver = self._causal_driver(out)
            head, tail, ratio = self._head_tail_stats(driver)
            eps_before = float(self.causal.epsilon)

            causal_weights = self.causal.compute_weights(driver)
            per_time_weighted = causal_weights * per_time_total

            topk_active = bool(
                self.config.use_topk_timepoints and (epoch >= self.topk_start_epoch)
            )
            if topk_active:
                loss, topk_stats = self._topk_term(
                    out, per_time_total, per_time_weighted, causal_weights, gates
                )
            else:
                loss = per_time_weighted.mean()
                topk_stats = {"topk_k": 0, "topk_mean": 0.0, "topk_max": 0.0, "topk_ratio": 0.0}

            eps_after = eps_before
            if self.config.causal_anneal_enable:
                eps_after = self._anneal_causal_epsilon(ratio)

            stats = {
                "causal_min": float(causal_weights.min().detach().cpu()),
                "causal_max": float(causal_weights.max().detach().cpu()),
                "causal_ess": float(effective_sample_size(causal_weights)),
                "causal_epsilon": eps_before,
                "causal_epsilon_next": float(eps_after),
                "newton_head_mean": float(head),
                "newton_tail_mean": float(tail),
                "newton_tail_head_ratio": float(ratio),
            }
            stats.update(topk_stats)
            return loss, stats

        # Fixed-weight loss without causal weighting.
        loss = (
            gates["w_newton"] * out["newton"]
            + gates["w_E"] * out["energy"]
            + gates["w_mom"] * out["momentum"]
            + gates["w_P"] * out["power"]
        )
        stats = {
            "causal_epsilon": float(self.causal.epsilon),
            "causal_epsilon_next": float(self.causal.epsilon),
            "newton_head_mean": float("nan"),
            "newton_tail_mean": float("nan"),
            "newton_tail_head_ratio": float("nan"),
        }
        return loss, stats

    def _tail_term(self, out, epoch):
        """Return the late-window penalty and diagnostics."""
        cfg = self.config
        stats = {"tail_loss": 0.0, "tail_gate": 0.0, "tail_k": 0,
                 "tail_energy": 0.0, "tail_newton": 0.0}

        if "newton_per_time" not in out or "energy_per_time" not in out:
            return None, stats
        if cfg.tail_energy_w <= 0.0 and cfg.tail_newton_w <= 0.0:
            return None, stats

        nT = int(out["newton_per_time"].numel())
        tail_frac = max(0.0, min(1.0, float(cfg.tail_loss_frac)))
        k_tail = max(1, int(round(tail_frac * nT))) if tail_frac > 0.0 else 0
        if k_tail == 0:
            return None, stats

        start_epoch = int(round(max(0.0, min(1.0, cfg.tail_start_frac)) * float(cfg.n_epochs)))
        ramp_epochs = max(1, int(round(max(0.0, cfg.tail_ramp_frac) * float(cfg.n_epochs))))
        gate = 0.0 if epoch < start_epoch else min(
            1.0, float(epoch - start_epoch) / float(ramp_epochs)
        )

        L_energy_tail = out["energy_per_time"][-k_tail:].mean()
        L_newton_tail = out["newton_per_time"][-k_tail:].mean()
        L_tail = gate * (
            cfg.tail_energy_w * L_energy_tail + cfg.tail_newton_w * L_newton_tail
        )
        stats = {
            "tail_loss": float(L_tail.detach().cpu()),
            "tail_gate": float(gate),
            "tail_k": int(k_tail),
            "tail_energy": float(L_energy_tail.detach().cpu()),
            "tail_newton": float(L_newton_tail.detach().cpu()),
        }
        return L_tail, stats

    def _guarded_step(self, epoch: int):
        """Clip gradients and skip anomalous steps."""
        g_mlp = param_grad_norm(self.network.mlp.parameters())
        g_timeenc = param_grad_norm(self.network.time_encoder.parameters())
        g_icenc = param_grad_norm(self.network.ic_encoder.parameters())
        g_total = math.sqrt(g_mlp ** 2 + g_timeenc ** 2 + g_icenc ** 2)

        if not hasattr(self, "_grad_ema"):
            self._grad_ema = g_total
        else:
            self._grad_ema = 0.95 * self._grad_ema + 0.05 * min(g_total, self._grad_ema * 5)

        skip = (g_total > max(5.0 * self._grad_ema, 2.0)) and (epoch > 50)
        if skip:
            self.optimizer.zero_grad(set_to_none=True)
            if epoch % self.diagnostics_every == 0:
                print(f"[epoch {epoch}] SKIPPED: grad={g_total:.3e} vs ema={self._grad_ema:.3e}")
        else:
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=0.5)
            self.optimizer.step()

        grad_stats = {
            "g_total": float(g_total),
            "g_mlp": float(g_mlp),
            "g_timeenc": float(g_timeenc),
            "g_icenc": float(g_icenc),
        }
        return skip, grad_stats

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def train_step(self, epoch: int) -> Dict[str, float]:
        self.network.train()
        self._set_learning_rate_for_epoch(epoch)
        self.optimizer.zero_grad(set_to_none=True)

        t = generate_collocation_points(self.config, epoch=epoch, device=self.device)

        cfg = self.config
        need_per_time = (
            bool(cfg.use_causal_training)
            or cfg.tail_energy_w > 0.0
            or cfg.tail_newton_w > 0.0
            or self.use_power_aug_lagrangian
        )

        out = self.physics_loss(
            t, self.network, self.r0, self.v0, self.a0,
            return_diagnostics=True,
            return_per_time=need_per_time,
            return_components=True,
        )

        L_newton = out["newton"]
        L_momentum = out["momentum"]
        L_energy = out["energy"]
        L_power = out.get("power", torch.tensor(0.0, device=self.device))

        if self.use_power_aug_lagrangian:
            power_violation = out["power_per_time"].mean()
            L_power_AL = self.power_constraint.compute_loss(out["power_per_time"], epoch)
        else:
            power_violation = L_power.detach()
            L_power_AL = torch.zeros((), device=self.device, dtype=L_power.dtype)

        E_mean = out.get("E_mean", float("nan"))
        E_std = out.get("E_std", float("nan"))

        scalars = [float(x.detach().cpu()) for x in (L_newton, L_momentum, L_energy, L_power)]
        if not all(np.isfinite(scalars)):
            print("Non-finite losses detected:", scalars)
            return {
                "total_loss": float("nan"),
                "newton": scalars[0], "momentum": scalars[1],
                "energy": scalars[2], "power": scalars[3],
                "power_al": float(L_power_AL.detach().cpu()),
                "E_mean": E_mean, "E_std": E_std,
            }

        gates = self._loss_gates(epoch)
        loss, weight_stats = self._weighted_loss(out, epoch, gates)

        L_tail, tail_stats = self._tail_term(out, epoch)
        if L_tail is not None:
            loss = loss + L_tail

        # Add the global AL power term after time weighting.
        if self.use_power_aug_lagrangian:
            loss = loss + L_power_AL

        loss.backward()
        skipped, grad_stats = self._guarded_step(epoch)

        power_al_updated = False
        if (not skipped) and self.use_power_aug_lagrangian:
            self.power_constraint.update(float(power_violation.detach().cpu()), epoch)
            power_al_updated = True

        # ---- diagnostics ----
        colloc_stats = summarize_collocation(t, dt=float(cfg.dt), T_final=float(cfg.T_final))
        diag = {
            "epoch": int(epoch),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
            "loss_total": float(loss.detach().cpu()),
            "loss_newton": float(L_newton.detach().cpu()),
            "loss_momentum": float(L_momentum.detach().cpu()),
            "loss_energy": float(L_energy.detach().cpu()),
            "loss_power": float(L_power.detach().cpu()),
            "loss_power_al": float(L_power_AL.detach().cpu()),
            "power_al_violation": float(power_violation.detach().cpu()),
            "power_al_lambda": float(self.power_constraint.lam) if self.power_constraint else 0.0,
            "power_al_mu": float(self.power_constraint.mu) if self.power_constraint else 0.0,
            "power_al_updated": bool(power_al_updated),
            "gate_newton": float(gates["w_newton"]),
            "gate_momentum": float(gates["w_mom"]),
            "gate_energy": float(gates["w_E"]),
            "gate_power": float(gates["w_P"]),
            "power_gate": float(gates["power_gate"]),
            "E_mean": float(E_mean),
            "E_std": float(E_std),
            "power_rms": float(out.get("power_rms", 0.0)),
            "power_rms_raw": float(out.get("power_rms_raw", 0.0)),
            "min_pair_dist_mean": float(out.get("min_pair_dist_mean", float("nan"))),
            "min_pair_dist_min": float(out.get("min_pair_dist_min", float("nan"))),
            "frac_pairs_near_rc_mean": float(out.get("frac_pairs_near_rc_mean", float("nan"))),
            "frac_pairs_close_mean": float(out.get("frac_pairs_close_mean", float("nan"))),
            "accel_rms_mean": float(out.get("accel_rms_mean", float("nan"))),
            "force_over_m_rms_mean": float(out.get("force_over_m_rms_mean", float("nan"))),
            "newton_rms_mean": float(out.get("newton_rms_mean", float("nan"))),
            "accel_force_rel_mismatch_mean": float(
                out.get("accel_force_rel_mismatch_mean", float("nan"))
            ),
            **grad_stats,
            **{f"colloc_{k}": v for k, v in colloc_stats.items()},
            **weight_stats,
            **tail_stats,
        }

        if (epoch % self.diagnostics_every) == 0:
            self._log_epoch(epoch, t, out, loss, gates, diag)

        append_jsonl(self.diag_path, diag)

        result = {
            "total_loss": float(loss.detach().cpu()),
            "newton": float(L_newton.detach().cpu()),
            "momentum": float(L_momentum.detach().cpu()),
            "energy": float(L_energy.detach().cpu()),
            "power": float(L_power.detach().cpu()),
            "power_al": float(L_power_AL.detach().cpu()),
            "E_mean": float(E_mean),
            "E_std": float(E_std),
        }

        self.loss_history["epoch"].append(int(epoch))
        self.loss_history["total"].append(result["total_loss"])
        self.loss_history["newton"].append(result["newton"])
        self.loss_history["dP"].append(result["momentum"])
        self.loss_history["dE"].append(result["energy"])
        self.loss_history["power"].append(result["power"])
        self.loss_history["power_al"].append(result["power_al"])

        for k in self.history:
            self.history[k].append(result[k])

        return result

    def _log_epoch(self, epoch, t, out, loss, gates, diag):
        """Log epoch diagnostics and save a per-time snapshot."""
        if "newton_per_time" in out:
            npt = out["newton_per_time"].detach()
            worst_i = int(torch.argmax(npt).item())
            frac = max(0.0, min(1.0, self.config.topk_frac))
            kN = max(1, int(round(frac * npt.numel())))
            diag.update({
                "newton_time_mean": float(npt.mean().detach().cpu()),
                "newton_time_p95": float(torch.quantile(npt, 0.95).detach().cpu()),
                "newton_time_max": float(npt.max().detach().cpu()),
                "newton_time_topk_mean": float(npt.topk(kN).values.mean().detach().cpu()),
                "newton_time_worst_t": float(t[worst_i].detach().cpu()),
            })

        print(
            f"[epoch {epoch:5d}] "
            f"loss={float(loss.detach().cpu()):.3e} "
            f"L_newton={diag['loss_newton']:.3e} "
            f"L_energy={diag['loss_energy']:.3e} "
            f"L_power={diag['loss_power']:.3e} "
            f"L_powerAL={diag['loss_power_al']:.3e} "
            f"eps={float(diag.get('causal_epsilon', float('nan'))):.3e} "
            f"tail/head={float(diag.get('newton_tail_head_ratio', float('nan'))):.2f} "
            f"gateN={gates['w_newton']:.3f} gateE={gates['w_E']:.3f} gateP={gates['w_P']:.3f} "
            f"tail={float(diag.get('tail_loss', 0.0)):.3e} | "
            f"grad={diag['g_total']:.3e}"
        )

        # Uniform-grid diagnostic snapshot.
        try:
            T = float(self.config.T_final)
            nT = int(self.config.n_time_points)
            t_eval = torch.linspace(0.0, T, nT, device=self.device, dtype=torch.float32)
            snap = self.physics_loss(
                t_eval, self.network, self.r0, self.v0, self.a0,
                return_diagnostics=True, return_per_time=True, return_components=True,
            )
            if self.config.use_causal_training and ("newton_per_time" in snap):
                driver_eval = snap["newton_per_time"].detach()
                if self.config.causal_normalize_driver:
                    driver_eval = torch.nan_to_num(driver_eval, nan=0.0, posinf=1.0e6, neginf=0.0)
                    driver_eval = driver_eval / driver_eval.mean().clamp_min(1e-12)
                causal_weights_eval = (
                    self.causal.compute_weights(driver_eval)
                    .detach().cpu().numpy().astype(np.float32)
                )
            else:
                causal_weights_eval = np.ones(nT, dtype=np.float32)

            snap_path = self.diag_dir / f"per_time_epoch_{epoch:05d}.npz"
            save_per_time_snapshot(
                snap_path, epoch, t_eval, snap, causal_weights_eval,
                self.config, self.physics_loss.cutoff,
            )
            print(f"[diag] saved per-time snapshot: {snap_path}")
        except Exception as e:
            print(f"[WARN] failed to save per-time snapshot at epoch {epoch}: {e}")

    # ------------------------------------------------------------------
    # Checkpointing and the outer loop
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str, epoch: int, metrics: Dict[str, float]):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        ckpt = {
            "config": asdict(self.config),
            "state_dict": self.network.state_dict(),
            "r0": self.r0.detach().cpu(),
            "v0": self.v0.detach().cpu(),
            "a0": self.a0.detach().cpu(),
            "epoch": int(epoch),
            "metrics": {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
        }
        if self.power_constraint is not None:
            ckpt["power_constraint"] = self.power_constraint.state_dict()
        torch.save(ckpt, path)

    def train(
        self,
        verbose: bool = True,
        checkpoint_dir: str = "./results",
        checkpoint_every: int = 200,
        keep_best: bool = True,
    ) -> Dict:
        best_loss = float("inf")

        for epoch in range(self.config.n_epochs):
            result = self.train_step(epoch)

            if checkpoint_every and (epoch % checkpoint_every == 0):
                self.save_checkpoint(
                    os.path.join(checkpoint_dir, "pinn_checkpoint_last.pt"),
                    epoch=epoch, metrics=result,
                )
            if keep_best and np.isfinite(result["total_loss"]) and result["total_loss"] < best_loss:
                best_loss = result["total_loss"]
                self.save_checkpoint(
                    os.path.join(checkpoint_dir, "pinn_checkpoint_best.pt"),
                    epoch=epoch, metrics=result,
                )
            if verbose and epoch % 100 == 0:
                print(
                    f"Epoch {epoch:5d} | Loss: {result['total_loss']:.2e} | "
                    f"Newton: {result['newton']:.2e} | "
                    f"Mom: {result['momentum']:.2e} | E_std: {result['E_std']:.2e}"
                )

        self.save_checkpoint(
            os.path.join(checkpoint_dir, "pinn_checkpoint_final.pt"),
            epoch=self.config.n_epochs - 1, metrics={"total_loss": best_loss},
        )

        os.makedirs(checkpoint_dir, exist_ok=True)
        loss_hist_path = os.path.join(checkpoint_dir, "loss_history.json")
        with open(loss_hist_path, "w") as f:
            json.dump(self.loss_history, f, indent=2)
        print(f"Saved loss history to: {loss_hist_path}")

        return self.history

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def _compute_kinematics(self, t: torch.Tensor):
        """Return (r, v, a) at arbitrary query times."""
        t_flat = t.view(-1)
        B = int(t_flat.numel())

        r0B = self.r0.unsqueeze(0).expand(B, -1, -1)
        v0B = self.v0.unsqueeze(0).expand(B, -1, -1)
        a0B = self.a0.unsqueeze(0).expand(B, -1, -1)

        r, g = self.network(t_flat, r0B, v0B, a0B)
        dg, d2g = g_time_derivatives(self.network, t_flat, r0B, v0B, a0B)

        v, a, _ = velocity_acceleration(
            self.config.ansatz_mode,
            t_flat.view(B, 1, 1),
            self.config.T_final,
            self.config.ansatz_warp_tau,
            v0B,
            a0B,
            g,
            dg,
            d2g,
        )
        return r, v, a

    def predict(self, t: torch.Tensor):
        """Return (r, v); gradients are required to compute v = dr/dt."""
        self.network.eval()
        t_dev = t.to(self.device)
        with torch.enable_grad():
            r, v, _ = self._compute_kinematics(t_dev)
        return r.detach().cpu(), v.detach().cpu()

    def predict_state(self, t: torch.Tensor):
        """Return (r, v, a) at query times."""
        self.network.eval()
        t_dev = t.to(self.device)
        with torch.enable_grad():
            r, v, a = self._compute_kinematics(t_dev)
        return r.detach().cpu(), v.detach().cpu(), a.detach().cpu()

    def compute_trajectory_energy(self, t: torch.Tensor) -> torch.Tensor:
        """Total energy along the predicted trajectory."""
        self.network.eval()
        t_dev = t.to(self.device)
        with torch.enable_grad():
            r, v, _ = self._compute_kinematics(t_dev)
        KE = 0.5 * self.config.mass * torch.sum(v ** 2, dim=(1, 2))
        PE = self.physics_loss.compute_lj_potential(r)
        return (KE + PE).detach().cpu()



# ==========================================================================
# Command-line interface.
# ==========================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train a DINaMo physics-informed trajectory network on one LAMMPS IC."
    )

    # Paths and run control.
    p.add_argument("--ic_dump", type=str, default="./lammps/post_nvt.dump")
    p.add_argument("--meta", type=str, default="./lammps/mdmeta.txt")
    p.add_argument("--output_dir", type=str, default="./results")
    p.add_argument("--config", type=str, default=None,
                   help="JSON run config (see configs/); CLI flags override it")
    p.add_argument("--checkpoint_every", type=int, default=200)
    p.add_argument("--device", type=str, default=None, help="cuda | cpu (default: auto)")

    def opt(name, type_, help_=""):
        p.add_argument(name, type=type_, default=None, help=help_)

    def flag(name, help_=""):
        # Leave unset flags at their MDConfig defaults.
        p.add_argument(name, action=argparse.BooleanOptionalAction, default=None, help=help_)

    # ---- horizon and collocation ----
    opt("--T_final", float, "training horizon (default: from mdmeta)")
    opt("--n_time_points", int, "collocation points (default: nve_steps + 1 on the MD grid)")
    flag("--collocation_on_md_grid")
    opt("--collocation_jitter_frac", float, "ablation path only")
    flag("--collocation_scramble")
    flag("--collocation_include_endpoints")

    # ---- model ----
    opt("--ansatz", str, "a0 | noa0 | warp_ballistic")
    opt("--ansatz_warp_tau", float)
    opt("--hidden_dim", int)
    opt("--n_hidden_layers", int)
    opt("--time_encoder_layers", int)
    opt("--ic_encoder_layers", int)

    # ---- optimizer / schedule ----
    opt("--optimizer", str, "adam | soap")
    opt("--lr", float)
    opt("--weight_decay", float)
    opt("--epochs", int)
    opt("--lr_eta_min", float)
    flag("--lr_late_restart_enable")
    opt("--lr_late_restart_frac", float)
    opt("--lr_late_restart_lr", float)
    opt("--encoder_lr_mult", float)
    opt("--mlp_lr_mult", float)

    # ---- force law ----
    opt("--cutoff_mode", str, "hard | smooth_shifted | smooth_raw")
    opt("--cutoff_skin_sigma", float)
    flag("--force_shift")
    flag("--lj_float64")

    # ---- residual weights and normalization ----
    opt("--newton_max", float)
    opt("--newton_ramp_epochs", int)
    opt("--momentum_w", float)
    opt("--energy_w", float)
    opt("--power_w", float)
    opt("--power_start_frac", float)
    opt("--power_ramp_frac", float)
    flag("--normalize_newton_by_force")
    opt("--newton_force_scale_floor", float)
    flag("--causal_normalize_driver")
    flag("--normalize_energy_by_scale")
    opt("--energy_scale", float, "s_E, the per-atom energy drift scale")
    flag("--normalize_power_by_scale")
    opt("--power_time_scale", float)
    opt("--power_scale_floor", float)

    # ---- augmented Lagrangian ----
    flag("--power_al")
    opt("--power_al_lambda_init", float)
    opt("--power_al_mu_init", float)
    opt("--power_al_mu_growth", float)
    opt("--power_al_mu_max", float)
    opt("--power_al_update_every", int)
    opt("--power_al_warmup_epochs", int)
    opt("--power_al_warmup_weight", float)
    opt("--power_al_violation_clip", float)

    # ---- causal weighting ----
    flag("--causal")
    opt("--causal_epsilon", float)
    flag("--causal_anneal_enable")
    opt("--causal_tail_frac", float)
    opt("--causal_tail_ratio_high", float)
    opt("--causal_epsilon_decay", float)
    opt("--causal_epsilon_growth", float)
    opt("--causal_epsilon_min", float)
    opt("--causal_epsilon_max", float)
    opt("--causal_energy_mix", float)
    opt("--causal_power_mix", float)

    # ---- tail emphasis ----
    opt("--tail_loss_frac", float)
    opt("--tail_start_frac", float)
    opt("--tail_ramp_frac", float)
    opt("--tail_energy_w", float)
    opt("--tail_newton_w", float)

    # ---- top-k mining ----
    flag("--use_topk")
    opt("--topk_frac", float)
    opt("--topk_min_k", int)
    flag("--topk_after_causal")
    opt("--topk_start_frac", float)
    opt("--topk_mode", str, "time_atom | time")

    # ---- diagnostics ----
    opt("--diagnostics_every", int)
    opt("--diagnostics_dir", str)

    return p


# CLI flag name -> MDConfig field, where they differ.
_FLAG_TO_FIELD = {
    "ansatz": "ansatz_mode",
    "optimizer": "optimizer_name",
    "lr": "learning_rate",
    "epochs": "n_epochs",
    "energy_scale": "energy_conservation_scale",
    "power_al": "use_power_aug_lagrangian",
    "causal": "use_causal_training",
    "use_topk": "use_topk_timepoints",
}

# Parser-level options that are not MDConfig fields.
_NON_CONFIG_ARGS = {
    "ic_dump", "meta", "output_dir", "config", "checkpoint_every", "device",
}


def cli_overrides(args: argparse.Namespace) -> dict:
    """Collect only the flags the user actually passed."""
    out = {}
    for k, v in vars(args).items():
        if k in _NON_CONFIG_ARGS or v is None:
            continue
        out[_FLAG_TO_FIELD.get(k, k)] = v
    return out


def load_config_file(path: str) -> dict:
    with open(path, "r") as f:
        blob = json.load(f)
    merged = {}
    merged.update(blob.get("config", {}))
    # Backward compatibility with older config files.
    merged.update(blob.get("trainer", {}))
    if not merged and isinstance(blob, dict):
        # Flat config files are accepted too.
        merged.update({k: v for k, v in blob.items() if k not in ("system",)})
    return merged


def resolve_time_grid(meta: dict, overrides: dict) -> dict:
    """Align T_final to the MD grid and set the collocation count."""
    dt = _get_float(meta, "timestep", 0.0005)
    on_grid = overrides.get(
        "collocation_on_md_grid", MDConfig.__dataclass_fields__["collocation_on_md_grid"].default
    )

    T_final = overrides.get("T_final", None)
    if T_final is None:
        T_final = _get_float(meta, "T_final", 0.02)

    nve_steps = max(1, int(round(float(T_final) / dt)))
    T_aligned = nve_steps * dt
    if abs(T_aligned - float(T_final)) > 1e-9:
        print(f"[INFO] aligning T_final={T_final} -> {T_aligned} (= {nve_steps} * dt)")

    n_time_points = overrides.get("n_time_points", None)
    if n_time_points is None:
        n_time_points = (nve_steps + 1) if on_grid else 200

    return {
        "T_final": float(T_aligned),
        "nve_steps": int(nve_steps),
        "n_time_points": int(n_time_points),
    }


def main(argv=None):
    args = build_parser().parse_args(argv)

    overrides = {}
    if args.config:
        overrides.update(load_config_file(args.config))
    overrides.update(cli_overrides(args))

    meta = read_mdmeta(args.meta)
    overrides.update(resolve_time_grid(meta, overrides))

    config, r0, v0 = load_ic_and_config(args.ic_dump, args.meta, overrides=overrides)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.output_dir, exist_ok=True)
    if "diagnostics_dir" not in overrides:
        config.diagnostics_dir = os.path.join(args.output_dir, "diagnostics")

    print("=" * 70)
    print("DINaMo training")
    print("=" * 70)
    print(f"  device        : {device}")
    print(f"  atoms         : {config.n_atoms}   box L = {config.box_length:.4f}")
    print(f"  dt            : {config.dt}   T_final = {config.T_final} "
          f"({config.nve_steps} steps)")
    print(f"  collocation   : {config.n_time_points} points, "
          f"md_grid={config.collocation_on_md_grid}")
    print(f"  ansatz        : {config.ansatz_mode} (tau={config.ansatz_warp_tau})")
    print(f"  network       : hidden={config.hidden_dim} x {config.n_hidden_layers}")
    print(f"  optimizer     : {config.optimizer_name}, lr={config.learning_rate}, "
          f"epochs={config.n_epochs}")
    print(f"  cutoff        : {config.cutoff} sigma, mode={config.cutoff_mode}, "
          f"force_shift={config.force_shift}")
    print(f"  weights       : w_N={config.newton_max} w_P={config.momentum_w} "
          f"w_E={config.energy_w}")
    print(f"  causal        : {config.use_causal_training} eps={config.causal_epsilon} "
          f"mix=(E {config.causal_energy_mix}, P {config.causal_power_mix})")
    print(f"  power AL      : {config.use_power_aug_lagrangian} "
          f"mu0={config.power_al_mu_init} warmup={config.power_al_warmup_epochs}")
    print(f"  topk          : {config.use_topk_timepoints} frac={config.topk_frac} "
          f"start={config.topk_start_frac} mode={config.topk_mode}")
    print(f"  tail          : frac={config.tail_loss_frac} start={config.tail_start_frac} "
          f"w=(E {config.tail_energy_w}, N {config.tail_newton_w})")
    print(f"  output        : {args.output_dir}")
    print("=" * 70)

    trainer = MDPINNTrainer(config, r0, v0, device=device)
    history = trainer.train(
        verbose=True,
        checkpoint_dir=args.output_dir,
        checkpoint_every=args.checkpoint_every,
        keep_best=True,
    )

    hist_path = os.path.join(args.output_dir, "training_history.json")
    with open(hist_path, "w") as f:
        json.dump(
            {k: [float(x) if np.isfinite(x) else None for x in v] for k, v in history.items()},
            f, indent=2,
        )
    print(f"Saved training history to: {hist_path}")

    cfg_path = os.path.join(args.output_dir, "resolved_config.json")
    with open(cfg_path, "w") as f:
        json.dump(asdict(config), f, indent=2)
    print(f"Saved resolved config to: {cfg_path}")


if __name__ == "__main__":
    main()
