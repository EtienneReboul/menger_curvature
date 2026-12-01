# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!--
The rules for this file:
  * entries are sorted newest-first.
  * summarize sets of changes - don't reproduce every git log comment here.
  * don't ever delete anything.
  * keep the format consistent:
    * do not use tabs but use spaces for formatting
    * 79 char width
    * YYYY-MM-DD date format (following ISO 8601)
  * accompany each entry with github issue/PR number (Issue #xyz)
-->
## [1.1.2] - 2026-12-01

### Added in 1.1.2

- Benchmark suite (`benchmarks/`): performance metrics, parallel RMSF
  comparison, multiprocessing start-method (fork vs spawn) comparison,
  tubulin protofilament analyses and figure regeneration scripts,
  SLURM batch scripts for the CAIUS cluster, and the resulting
  benchmark data used for the paper.

### Fixed in 1.1.2

- Numba kernel warm-up in `MengerCurvature` now runs once per process
  (class-level flag) so JIT compilation time is no longer attributed
  to the first analysed frame, nor repeated for each new instance.

### Changed in 1.1.2

- Removed JOSS paper files and the draft-pdf workflow.
- CI fixes; added `pytest-timeout` to the test environment.

### Notes for 1.1.2

Reference version for the benchmarks reported in the paper.

## [1.1.1] - 2026-06-01

### Changed in 1.1.1

- Added resid to visualisation and menger curvature for case where starting resid is not 0.

### Notes for 1.1.1

Mostly there to absorb the high number of commits that were made for JOSS submission. Minimal change in code

## [1.1.0] - 2026-01-20

### Added in 1.1.0

- Added a visualisation module
- Implement multiprocessing via Analysis class (multiprocessing/dask backend)
- Added section to tutorial notebook  for convergence analysis

### Changed in 1.1.0

- Refactor notebook tutorial to use visualisation module
- Depreciated the run_parallel method of menger_curvature class

## [1.0.0] - 2024-04-03

### Added in 1.0.0

- First version to be registered as an MDAKit
- Documentation with Sphinx support for API reference

### Changed in 1.0.0

- Multiple format fixes in Menger curvature module docstrings for Sphinx compliance

## [0.3.1] - 2024-03-26

### Changed in 0.3.1

- Minor change in README for better documentation
- Added better version control for numpy (=<2.1) in pyproject.toml.To prevent mismatch with numba (0.6.0) own numpy dependencies

## [0.3.0] - 2024-03-14

### Added in O.3.0

- Notebook for benchmarking Metrics : Neq,RMSF,Menger Curvature
- Notebooks for generating Figures for paper
- Additionnal handmade figures for paper

### Changed in 0.3.0

- changed order of test in Menger class :  spacing -> selection => selection -> spacing
- Correct typo in documentation where argument select was wrongly refered as selection

## [0.2.0] - 2024-03-04

### Added in 0.2.0

- Better error handling for spacing and selection parameters
- Improved documentation with usage examples

## [0.1.0] - 2024-02-28

### Added in 0.1.0

- Initial release
- MengerCurvature analysis class
- Parallel computation support
- Support for MDAnalysis trajectories
- Unit test suite with code coverage

### Dependencies

- NumPy
- MDAnalysis
- Numba
