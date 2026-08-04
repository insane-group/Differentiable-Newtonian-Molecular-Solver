# DiNaMo — Differentiable Newtonian Molecular Solver

DiNaMo is a trajectory-unsupervised, physics-informed neural solver for molecular dynamics. It learns particle trajectories from an initial molecular state while enforcing Newtonian dynamics and Lennard-Jones physics during training.

The implementation is written in PyTorch and is designed around a molecular initial-value problem loaded from LAMMPS output.

## Features

DiNaMo includes:

- neural molecular trajectory prediction;
- hard initial-condition trajectory ansatzes;
- first- and second-order time derivatives using `torch.func`;
- Lennard-Jones force and potential calculations;
- hard and smoothed force cutoffs;
- Newton, momentum, energy, and power residuals;
- causal residual weighting;
- augmented-Lagrangian power constraints;
- tail-loss emphasis and top-k residual mining;
- LAMMPS initial-condition loading;
- configurable collocation grids;
- checkpoints and training diagnostics.

## Installation

DiNaMo requires Python 3.11 or newer.

```bash
git clone https://github.com/insane-group/Differentiable-Newtonian-Molecular-Solver.git
cd Differentiable-Newtonian-Molecular-Solver

python -m venv .venv
source .venv/bin/activate
pip install -e .
```

The core dependencies are NumPy and PyTorch. Adam is supported out of the box. The optional SOAP optimizer requires a compatible `soap` Python module to be available separately.

## Input

DiNaMo requires:

1. a LAMMPS dump containing the initial molecular state;
2. a `key=value` metadata file describing the simulation.

The LAMMPS dump must contain at least:

```text
id x y z vx vy vz
```

DiNaMo reads the last complete frame, sorts atoms by `id`, wraps positions into the primary periodic box, and removes center-of-mass velocity drift.

A minimal metadata file can look like:

```text
timestep=0.0005
T_final=0.12
cutoff=2.5
mass=1.0
epsilon=1.0
sigma=1.0
```

Other supported metadata includes `box_length`, `temperature`, `shift`, `dump_stride`, `nve_steps`, `rdf_bins`, and `rdf_rmax`.

## Quick start

```bash
dinamo \
  --ic_dump ./lammps/post_nvt.dump \
  --meta ./lammps/mdmeta.txt \
  --config ./src/dinamo/configs/base.json \
  --output_dir ./results
```

You can inspect all available options with:

```bash
dinamo --help
```

## Configuration

Three starting configurations are included:

```text
src/dinamo/configs/base.json
src/dinamo/configs/dense.json
src/dinamo/configs/extended.json
```

Values from the JSON configuration are loaded first. Explicit command-line arguments override them.

## Outputs

Training results are stored under `--output_dir`, including checkpoints, `training_history.json`, `resolved_config.json`, and diagnostic snapshots.

## Project structure

```text
.
├── CITATION.cff
├── LICENSE
├── README.md
├── pyproject.toml
└── src
    └── dinamo
        ├── __init__.py
        ├── ansatz.py
        ├── cli.py
        ├── collocation.py
        ├── config.py
        ├── derivatives.py
        ├── diagnostics.py
        ├── lammps_io.py
        ├── network.py
        ├── physics.py
        ├── trainer.py
        ├── weighting.py
        └── configs
            ├── base.json
            ├── dense.json
            └── extended.json
```

The previous PyTorch-Lightning/MNIST project scaffold is not required by DiNaMo and is intentionally removed.

## Citation

If you use DiNaMo in research, please cite the software:

```bibtex
@software{insane_group_dinamo,
  author  = {{INSANE Group}},
  title   = {DiNaMo: Differentiable Newtonian Molecular Solver},
  version = {1.0.0},
  url     = {https://github.com/insane-group/Differentiable-Newtonian-Molecular-Solver},
  license = {Apache-2.0}
}
```

Machine-readable citation information is provided in [`CITATION.cff`](CITATION.cff).

## License

DiNaMo is released under the Apache License 2.0. See [`LICENSE`](LICENSE).
