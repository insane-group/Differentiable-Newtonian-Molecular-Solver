"""LAMMPS metadata and initial-condition loading."""

from typing import Dict, Optional, Tuple

import torch

from .config import MDConfig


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
