"""Collocation grids and summary statistics."""

import numpy as np
import torch

from .config import MDConfig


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
