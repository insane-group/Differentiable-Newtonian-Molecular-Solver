"""Training diagnostics and per-time snapshots."""

import json
import math

import numpy as np
import torch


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
