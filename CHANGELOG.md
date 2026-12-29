# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Breaking: the boundary condition at the outer boundary is chosen with
  `Simulation(boundary_condition="temperature" | "adiabatic")`, and
  `FieldInput(layout=...)` is removed (passing it raises `TypeError`). The
  default is `"temperature"`: a multi-borehole field now gets the Kusuda
  temperature plus the FLS penalty instead of the adiabatic condition, which
  is slower and gives different results. To migrate, replace
  `layout="regular"` (the old default) with
  `Simulation(boundary_condition="adiabatic")`, and drop `layout="irregular"`.
- Breaking: `run()` returns a dict of named arrays chosen with
  `Simulation(output=OutputConfig(...))`, in RAM or streamed to a directory
  read back by `carm.load_results`; `T_history`, `run(history_path=)` and
  `run(save_results=)` are removed.
- Progress messages go through the standard `logging` module (logger
  `carm.simulation.solver`) instead of `print`, so they are hidden unless the
  application turns logging on: running time at INFO, the per-step Picard
  line of `HeatFluxMode` runs at DEBUG.
- `T_ext`/`SolarRad` series longer than `n_steps` now raise a `UserWarning`
  instead of printing a message.

### Added

- With `boundary_condition="adiabatic"`, `run()` issues a `UserWarning` when
  the condition is an approximation: series connection, mass flows or (in
  parallel) inlet temperatures that differ between boreholes, or a single
  borehole, which then models one cell of an infinite field of identical
  boreholes spaced `2·rn` apart.
- A warning is logged when a Picard step reaches the iteration limit without
  converging.

### Removed

- The per-solve linear-system residual check, which re-verified the direct
  solver on every Picard iteration.

## [0.4.0] - 2026-12-22

### Added

- Load aggregation for the FLS thermal interference: past heat loads are
  averaged over aggregation cells (the cell layout of Claesson and Javed,
  2012, with exact cell means) and the FLS response is needed only at the
  cell edges, so the time per step stays roughly constant over the run.
- `Simulation.fls_aggregation` (`FiniteLineSolution` keyword `aggregation`)
  switches load aggregation on or off.

### Changed

- Load aggregation is on by default. Multi-borehole results change slightly
  (well below 1 % of the FLS penalty); `fls_aggregation=False` gives the
  previous full-superposition results exactly. Single-borehole runs are
  unaffected.
- `fls_cache_dir` and `FiniteLineSolution.response_matrix` only serve full
  superposition: with load aggregation on, the cache is ignored with a
  warning and `response_matrix` raises an error.

## [0.3.0] - 2026-12-18

### Changed

- `Helical`: the helix pipe now uses curved-pipe convection correlations
  instead of the straight-pipe ones: Manlapaz-Churchill (1981) below the
  critical Reynolds number of Schmidt (1967), Gnielinski (1986) for coils
  above Re = 2.2e4, linear in Re between, with the pitch-corrected curvature
  diameter (VDI Heat Atlas G3). Results change for every helical borehole.
  New attributes `Helical.Dw` and `Helical.Re_crit`.

### Fixed

- Laminar Nusselt number (Re <= 2000) of straight pipes used a fixed Re = 2000
  instead of the actual Re, so every laminar flow got the same convective
  coefficient. Affects SingleUtube, DoubleUtube, Coaxial and the straight pipe
  of Helical at laminar flow.

## [0.2.2] - 2026-10-13

### Fixed

- FLS `sqrt` mode now uses the receiver's equivalent radius, as documented.
  Results change only for fields with Voronoi cells of different sizes.
  Old FLS cache files are recomputed.

### Added

- Python 3.14 support.
- Documentation: references page, FLS method comparison and limitations.

## [0.2.1] - 2026-10-13

### Changed

- System matrices and their factorizations are cached per run and rebuilt only
  for a ground radius `rn`, mass flow and adiabatic flag not seen before (or
  after a material property change). Boreholes with the same `rn` share one
  factorization. Results are unchanged.
- The cache has no size limit: it holds one factorization per distinct
  `(rn, mass flow, adiabatic)` value. Flows that switch between a few fixed
  values keep it small; continuously varying flows make it grow with the
  number of distinct values.

## [0.2.0] - 2026-10-09

### Added

- Opt-in FLS response cache: `Simulation(..., fls_cache_dir=...)`. The FLS
  response increments are stored in that folder as `.npy` files keyed by a
  hash of the field, ground and time-step inputs they depend on, with a `.json`
  sidecar. Later simulations of the same field reuse them memory-mapped; a
  cached file from a longer run serves any shorter run by slicing.
- Opt-in disk-backed history: `Simulation.run(..., history_path=...)` writes
  `T_history` to a float32 `.npy` memmap as the run goes, instead of keeping
  it in RAM. With `save_results=True` the `.npz` stores `history_path` in place
  of `T_history`.
- Memory check: `Simulation.run()` raises `MemoryError` before the first step
  when an in-RAM `T_history` would not fit in the available memory, naming the
  sizes and suggesting `history_path=` (and `fls_cache_dir=` when the FLS
  increments are held in RAM). This also affects existing calls without the
  new arguments. Adds the `psutil` dependency.
- FLS image source: `Simulation(..., fls_image=True)` and
  `FiniteLineSolution(..., fls_image=True)` add the image part of the Finite
  Line Source. Tested against
  pygfunction `finite_line_source(..., imgSource=True)`. The FLS cache key
  includes `fls_image` and `D` (cache format version 2, so earlier cache files
  are not reused).

### Changed

- The FLS image source is on by default (`fls_image=True`).
- FLS load superposition is computed from response increments built once, as
  one matrix-vector product per step. `FiniteLineSolution` keeps only the increments;
  `response_matrix` is rebuilt from them on access.

## [0.1.0] - 2026-09-21

Initial public release.

### Added

- Single and multi-borehole field configurations
- Supported BHE types: single U-tube, double U-tube, coaxial, helical
- Ground stratification support
- Surface boundary conditions (solar radiation, sky radiation, convection)
- Voronoi-based field decomposition for multi-borehole layouts
- Finite Line Source (FLS) thermal interference model
- Parallel and series borehole connection modes
- Heat flux mode: drive the simulation from a heat pump-side thermal load and
  supply temperature, with heat pump COP/EER performance accounted for
- Time-variable grout thermophysical properties driven by soil moisture
  content (irrigation/precipitation input)

[0.2.1]: https://github.com/BETALAB-team/pyCaRM/releases/tag/v0.2.1
[0.2.0]: https://github.com/BETALAB-team/pyCaRM/releases/tag/v0.2.0
[0.1.0]: https://github.com/BETALAB-team/pyCaRM/releases/tag/v0.1.0
