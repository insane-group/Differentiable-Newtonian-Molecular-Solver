"""Command-line interface for DINaMo training."""

import argparse
import json
import os
from dataclasses import asdict

import numpy as np
import torch

from .config import MDConfig
from .lammps_io import load_ic_and_config, read_mdmeta, _get_float, _get_int
from .trainer import MDPINNTrainer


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
