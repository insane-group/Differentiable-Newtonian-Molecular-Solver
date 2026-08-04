"""DINaMo training loop."""

import math
import os
from dataclasses import asdict
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from .ansatz import velocity_acceleration
from .collocation import generate_collocation_points, summarize_collocation
from .config import MDConfig
from .derivatives import g_time_derivatives
from .diagnostics import (
    append_jsonl,
    effective_sample_size,
    param_grad_norm,
    save_per_time_snapshot,
)
from .network import TrajectoryNetwork
from .physics import build_physics_loss
from .weighting import AugmentedLagrangianPower, CausalWeighting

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
