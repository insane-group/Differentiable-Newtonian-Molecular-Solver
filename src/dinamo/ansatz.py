"""Trajectory ansatz and its time derivatives."""

from typing import Dict, Tuple

import torch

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
