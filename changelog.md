# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- Runtime dependencies — allow `pandas` 3.x; raise floors for `scipy`
  and `statsmodels` so Python 3.15 can use prebuilt wheels on Windows;
  `pyarrow` moved to optional extra `parquet` (unused by `bayesian_ts`).
- `requires-python` — document support through 3.15 (`<3.16`).

## [0.0.1] - 2026-12-29

### Added

- `bayesian_ts` — re-export `DynamicLinearModel` from the package root.

### Changed

- `README.md` — objective, API reference, install paths, and development
  workflow.
- `pyproject_template.toml` — valid TOML `description` and PEP 508
  dependency ranges.

## [0.0.0] - 2026-12-29

### Added

- Initial `bayesian-ts` library: `DynamicLinearModel` for DLM fitting,
  `predict`, `update`, rolling `cross_validate`, optional smoothing and
  Bayesian monitoring.
- GitHub Actions CI — build wheel, generate `pdoc` HTML, publish to PyPI
  on `main`.