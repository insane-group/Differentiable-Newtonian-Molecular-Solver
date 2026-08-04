"""Time derivatives of the trajectory correction using forward-mode AD."""

import torch
from torch.func import jvp, vmap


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
