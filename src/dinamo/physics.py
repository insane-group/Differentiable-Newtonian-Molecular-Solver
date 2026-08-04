"""Lennard-Jones force law and physics residuals."""

from typing import Optional

import torch
import torch.nn as nn

from .ansatz import velocity_acceleration
from .config import MDConfig
from .derivatives import g_time_derivatives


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
