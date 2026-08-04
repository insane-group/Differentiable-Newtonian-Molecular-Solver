"""DINaMo run configuration."""

from dataclasses import dataclass
from typing import Optional, Tuple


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
