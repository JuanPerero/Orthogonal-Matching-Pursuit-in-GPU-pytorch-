# Changelog

All notable changes to this project are documented here.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.3.0] - 2026-11-30

### Changed
- The repository is now an installable Python package from its root
  (`pip install --no-build-isolation .` or `pip install git+...`):
  metadata in `pyproject.toml`, `setup.py` only builds the CUDA extension.
- The package moved from `OMPinGPU/ompingpu/` to `ompingpu/`; benchmarks to `benchmarks/`;
  the first version (`inverseOMP_v2/`) to `legacy/`, without compiled artifacts.
- `setup.py`: the extension is built whenever a CUDA toolkit is available (a visible GPU is
  no longer required); target architectures come from `TORCH_CUDA_ARCH_LIST` (PyTorch
  default otherwise); clear errors when PyTorch or `nvcc` are missing;
  `OMPINGPU_SKIP_CUDA_BUILD=1` installs without the extension.
- `--use_fast_math` is now opt-in (`OMPINGPU_FAST_MATH=1`) to keep full precision by default.
- Removed unused build flags (`-fopenmp`, `gomp`, forced `CC`/`CXX`) and the unused `numpy`
  dependency. Python ≥ 3.9 is required.
- Builds with setuptools ≥ 61. `setup.py` reports which Python is building, the real import
  error, CPU-only PyTorch builds, and the PyTorch < 2.2 / setuptools (`pkg_resources`)
  incompatibility, with the command to fix each case.
- Importing the package no longer prints messages; a missing extension emits a
  `RuntimeWarning` and the OMP functions raise a `RuntimeError` explaining how to fix it
  (previously the warning announced a non-existent pure-PyTorch fallback).
- `omp_batch` validates that `X` and `Y` share the dtype and that it is `float32`/`float64`;
  NaN detection emits a `RuntimeWarning` instead of printing.
- `omp_v4` is deprecated (emits `DeprecationWarning`).
- Single version number (`ompingpu.__version__`).

### Fixed
- **Wrong coefficients when a signal finishes early** (`omp_v5_inv`, used by `omp_batch`):
  when a signal in a batch stopped before `n_nonzero_coefs` atoms (e.g. a zero signal),
  `gather` read the first rows of `y.T @ X` instead of the rows of the active signals, so
  every later signal in the batch got incorrect coefficients. The same indexing was fixed in
  `omp_v5_fb`.
- `onlyinverse` referenced an undefined name.

### Added
- Test suite (`pytest`) comparing against `sklearn.linear_model.orthogonal_mp`, with a CPU
  emulation of the CUDA kernels so it runs without a GPU, plus GPU tests that run the real
  kernels when available.
- GitHub Actions workflow running the CPU tests.
- English README, Spanish README (`README.es.md`), `LICENSE` (MIT), `MANIFEST.in`, this changelog.

### Known issues
- `method="fb"` still gives wrong coefficients when a signal finishes early (the kernel
  writes `gamma` in compacted rows). Tracked by an `xfail` test.

## [0.2.0] - 2025-06-07 … 2026-02-27

- `OMPinGPU` package with batch processing (`omp_batch`) to bound GPU memory.
- `omp_v5_inv`: memory-optimised version of `omp_v4`.
- Forward-backward method (`omp_v5_fb`, kernels `step_cholesky_w_forward` and
  `step_fb_coeficients`).
- Batch-size benchmark notebook.

## [0.1.0] - 2024-12-02

- First version: `inverseOMPV2` extension with the `step_cholesky` kernel and `omp_v3`.
