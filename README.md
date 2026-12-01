# ompingpu — Orthogonal Matching Pursuit on GPU (PyTorch + CUDA)

[Español](README.es.md)

`ompingpu` is a batched implementation of the **Orthogonal Matching Pursuit (OMP)** sparse
coding algorithm for NVIDIA GPUs. It is written in PyTorch, with small custom CUDA kernels
for the incremental Cholesky update, and is designed to sparse-code hundreds of thousands
of signals over the same dictionary.

It was developed as a GPU equivalent of the `omp` function in the
[SPAMS](https://thoth.inrialpes.fr/people/mairal/spams/) library (see [Motivation](#motivation)).

> **Status:** alpha (v0.3.0). The API may still change.

## Contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [API](#api)
- [Equivalence with SPAMS and scikit-learn](#equivalence-with-spams-and-scikit-learn)
- [How it works](#how-it-works)
- [Benchmarks](#benchmarks)
- [Testing](#testing)
- [Known limitations](#known-limitations)
- [Repository structure](#repository-structure)
- [Motivation](#motivation)
- [References](#references)
- [License](#license)

## Features

- OMP for many signals at once, processed in configurable batches to bound GPU memory.
- Cholesky-based OMP (following Rubinstein et al., 2008): no least-squares problem is solved
  from scratch, the factorisation is updated one row per iteration.
- Two update strategies:
  - `method="inv"` (default, recommended): keeps the inverse Cholesky factor `L⁻¹`.
  - `method="fb"` (experimental): keeps `L` and uses incremental forward/backward substitution.
- `float32` and `float64` support.
- Results stay on the GPU as a regular `torch.Tensor`.

## Requirements

- Linux and an NVIDIA GPU.
- Python ≥ 3.9.
- [PyTorch](https://pytorch.org) with CUDA support, installed **before** `ompingpu`.
- A CUDA toolkit (`nvcc`) whose **major** version matches the one PyTorch was built with
  (`python -c "import torch; print(torch.version.cuda)"`).
- A C++ compiler supported by your `nvcc` (`gcc`/`g++`), e.g. `sudo apt install build-essential`
  or `conda install -c conda-forge gxx_linux-64 gcc_linux-64`.

## Installation

The package contains a CUDA extension that is compiled on your machine against the
PyTorch you already have installed. That is why `--no-build-isolation` is needed: without
it, pip would build inside a temporary environment with a different (or no) PyTorch.

```bash
# 1. Install PyTorch with CUDA (pick the command for your setup at https://pytorch.org)

# 2. Build tools (ninja makes compilation much faster)
pip install -U pip wheel ninja
#    Only if your PyTorch is older than 2.2 (e.g. 2.0.x / 2.1.x):
#    pip install "setuptools>=71,<82"

# 3a. Install directly from GitHub
pip install --no-build-isolation "git+https://github.com/JuanPerero/Orthogonal-Matching-Pursuit-in-GPU-pytorch-.git"

# 3b. ...or from a local clone
git clone https://github.com/JuanPerero/Orthogonal-Matching-Pursuit-in-GPU-pytorch-.git
cd Orthogonal-Matching-Pursuit-in-GPU-pytorch-
pip install --no-build-isolation .

# Development (editable install + test dependencies)
pip install --no-build-isolation -e ".[test]"
```

Check the installation:

```bash
python -c "import ompingpu, pprint; pprint.pprint(ompingpu.get_info())"
# 'cuda_extensions_available': True  -> the CUDA kernels were compiled and loaded
```

### Build options

Environment variables read by `setup.py` at install time:

| Variable | Effect |
|---|---|
| `CUDA_HOME` | Path of the CUDA toolkit, if it is not detected automatically. |
| `TORCH_CUDA_ARCH_LIST` | GPU architectures to compile for, e.g. `"8.6"` or `"7.5;8.6;8.9"`. By default, the GPUs visible during the build. Get yours with `python -c "import torch; print(torch.cuda.get_device_capability())"`. |
| `MAX_JOBS` | Number of parallel compilation jobs. |
| `OMPINGPU_FAST_MATH=1` | Compile the kernels with `--use_fast_math` (faster, less precise; off by default). |
| `OMPINGPU_SKIP_CUDA_BUILD=1` | Install the Python package without compiling the extension (CI, docs). The OMP functions then raise a clear error. |

Example: `TORCH_CUDA_ARCH_LIST="8.6" pip install --no-build-isolation .`

### Troubleshooting

| Message | Cause / solution |
|---|---|
| `PyTorch is required to build the CUDA extension` | `--no-build-isolation` is missing, or PyTorch is not installed for the Python shown in the message (e.g. another conda env). Check with `python -c "import torch"` and install with `python -m pip ...` so pip and Python match. |
| `torch.utils.cpp_extension could not be imported (... pkg_resources ...)` | PyTorch < 2.2 needs `pkg_resources`, which setuptools 70.x and ≥ 82 do not provide. Run `python -m pip install "setuptools>=71,<82"`. |
| `... is a CPU-only build and cannot compile CUDA extensions` | Install a CUDA build of PyTorch (`--index-url https://download.pytorch.org/whl/cu130`, `cu126`, ...). |
| `CUDA toolkit not found (nvcc)` | Install a CUDA toolkit matching `torch.version.cuda` and/or set `CUDA_HOME`. |
| `The detected CUDA version ... mismatches the version that was used to compile PyTorch` | `nvcc` and PyTorch use different major CUDA versions; align them. |
| `no kernel image is available for execution on the device` | The extension was built for another GPU architecture. Reinstall with the right `TORCH_CUDA_ARCH_LIST` and `--force-reinstall --no-cache-dir`. |
| `cuda_extensions_available: False` when running from the repository folder | Python is importing the source folder (without the compiled `.so`) instead of the installed package. Use an editable install (`-e`) or run from another directory. |

## Quick start

```python
import torch
from ompingpu import omp_batch

device = "cuda"
signal_dim, n_atoms, n_signals, K = 256, 512, 100_000, 10

# Dictionary: one atom per column, each with unit L2 norm
D = torch.randn(signal_dim, n_atoms, device=device)
D /= D.norm(dim=0, keepdim=True)

# Signals: one per column
Y = torch.randn(signal_dim, n_signals, device=device)

coefs = omp_batch(D, Y, n_nonzero_coefs=K, batch_size=5000)   # (n_signals, n_atoms)
Y_hat = D @ coefs.T                                            # approximation of Y
```

## API

### `omp_batch(X, Y, n_nonzero_coefs, batch_size=20000, method="inv", **kwargs)`

Main entry point. For every column `y` of `Y`, finds a vector `g` with at most
`n_nonzero_coefs` non-zeros such that `y ≈ X @ g`.

| Argument | Description |
|---|---|
| `X` | Dictionary, `torch.Tensor` of shape `(signal_dim, n_atoms)`. Columns (atoms) **must have unit L2 norm**. |
| `Y` | Signals, `torch.Tensor` of shape `(signal_dim, n_signals)`, same device and dtype as `X` (`float32`/`float64`, on CUDA). |
| `n_nonzero_coefs` | Maximum number of non-zero coefficients per signal (K). |
| `batch_size` | Signals per batch. Controls peak memory (see [Benchmarks](#benchmarks)). |
| `method` | `"inv"` (default) or `"fb"` (experimental). |
| `**kwargs` | Forwarded to the per-batch function, e.g. `XTX` (precomputed Gram matrix `X.T @ X`). `tol` is accepted but not used yet. |

Returns a dense tensor of shape `(n_signals, n_atoms)` on the same device: row `i` holds the
coefficients of `Y[:, i]`.

A signal stops adding atoms before reaching K if the atom most correlated with its residual
was already selected (e.g. a zero or perfectly represented signal); its remaining
coefficients are zero.

### Other functions

| Function | Description |
|---|---|
| `omp_v5_inv(X, y, XTX=None, n_nonzero_coefs=None, tol=1e-2, device=None)` | One batch, `inv` method (used by `omp_batch`). No input validation. |
| `omp_v5_fb(...)` | One batch, `fb` method (experimental). |
| `omp_v4(...)` | Previous implementation. **Deprecated**: fails when a signal stops early. |
| `get_info()` | Dictionary with package, PyTorch and CUDA versions, GPUs and whether the extension is loaded. |
| `CUDA_AVAILABLE`, `CUDA_EXTENSIONS_AVAILABLE` | Flags set at import time. |

## Equivalence with SPAMS and scikit-learn

Note that the argument names differ: in `ompingpu`, `X` is the **dictionary**.

| | `ompingpu.omp_batch` | `spams.omp` | `sklearn.linear_model.orthogonal_mp` |
|---|---|---|---|
| Dictionary | `X`, `(signal_dim, n_atoms)` | `D`, `(m, p)` | `X`, `(n_samples, n_features)` |
| Signals | `Y`, `(signal_dim, n_signals)` | `X`, `(m, n)` | `y`, `(n_samples, n_targets)` |
| Sparsity | `n_nonzero_coefs` | `L` | `n_nonzero_coefs` |
| Error target | not available yet | `eps`, `lambda1` | `tol` |
| Output | dense `torch.Tensor` `(n_signals, n_atoms)` | sparse matrix `(p, n)` | `ndarray` `(n_features, n_targets)` |

To get the SPAMS/scikit-learn orientation use `coefs.T` (or `coefs.T.to_sparse()`).
The test suite checks that `omp_batch` matches `sklearn.linear_model.orthogonal_mp`
(up to `1e-10` in `float64`).

## How it works

For each batch of signals and each iteration `k = 0 … K-1`:

1. Correlate the residuals with the dictionary, `c = Xᵀ r`, and select, per signal, the
   atom with the largest `|c|`. If it was already selected, that signal stops.
2. Update the Cholesky factor `L` of the Gram matrix of the selected atoms `G_I = X_Iᵀ X_I`:
   the new row is `[wᵀ, √(1 − wᵀw)]`, with `L w = G_{I,new}` (unit-norm atoms).
   - `inv`: `w = L⁻¹ G_{I,new}` and the CUDA kernel `step_cholesky` appends the new row of
     `L⁻¹`. Coefficients: `γ_I = L⁻ᵀ L⁻¹ (Xᵀy)_I`.
   - `fb`: the CUDA kernel `step_cholesky_w_forward` solves `L w = G_{I,new}` by forward
     substitution, and `step_fb_coeficients` solves `L Lᵀ γ_I = (Xᵀy)_I` reusing the
     previous forward steps.
3. Update the residual `r = y − X_I γ_I`.

Each kernel uses one CUDA thread per signal. Signals that have finished are dropped from
the Cholesky buffers, so the kernels only process active signals.

## Benchmarks

On random data (500,000 signals, `signal_dim = n_atoms = 1024`, K = 10, `float32`), the
best total time was obtained with batches of a few thousand signals (~8.5 s, ~59,000
signals/s with `batch_size = 5000`). Peak GPU memory grows about 60 KB per signal in the
batch. On a 12 GB GPU, batches of 200,000 signals ran out of memory.

See [`benchmarks/`](benchmarks/README.md) for the notebook, raw results and figures.

![Batch-size benchmark](benchmarks/batch_size/omp_batch_benchmark.png)

## Testing

```bash
pip install --no-build-isolation -e ".[test]"
pytest
```

- Tests that need a GPU (marked `cuda`) run the real kernels and are skipped automatically
  when no GPU or compiled extension is available.
- The rest run anywhere: `tests/kernel_emulation.py` reproduces the three CUDA kernels in
  PyTorch on the CPU, so the algorithm can be checked against scikit-learn without a GPU.
  This is also what the GitHub Actions workflow runs.

## Known limitations

- Atoms must have unit L2 norm; this is not checked.
- Only a fixed number of non-zeros (K) is supported. `tol` is accepted but ignored; there is
  no stopping on residual error (SPAMS `eps` / `lambda1`) yet.
- `method="fb"` gives wrong coefficients when a signal in the batch stops before K atoms
  (tracked by an `xfail` test). Use `method="inv"`.
- CUDA tensors only (no CPU fallback), `float32`/`float64` only.
- The kernels run on the current CUDA device and the default stream. With several GPUs,
  call `omp_batch` inside `with torch.cuda.device(X.device):`.
- CUDA launch/runtime errors inside the extension are printed instead of raised (input
  checks such as device or contiguity do raise).
- The kernels use 32-bit offsets: `batch_size × K²` must stay below 2³¹.

## Repository structure

```
.
├── ompingpu/                  # Python package
│   ├── __init__.py            # public API, version, get_info()
│   ├── omp.py                 # OMP algorithms (omp_batch, omp_v5_inv, omp_v5_fb, omp_v4)
│   └── cuda/                  # CUDA extension (compiled at install time)
│       ├── inverse_omp.cpp    # pybind11 bindings and checks
│       ├── inverse_omp.h
│       └── step_cholesky_kernel.cu
├── tests/                     # pytest suite + CPU emulation of the kernels
├── benchmarks/                # benchmark notebook and results (not installed)
├── legacy/                    # first version (inverseOMP_v2), unmaintained
├── pyproject.toml             # package metadata
├── setup.py                   # CUDA extension build
├── CHANGELOG.md
└── LICENSE
```

## Motivation

The project started as a GPU replacement for the OMP function of the SPAMS library.
During experiments with SPAMS some instabilities were observed: comparing the algorithm
step by step revealed occasional numerical differences, and in some runs (e.g. under the
Visual Studio Code debugger) SPAMS OMP returned matrices filled with zeros. The causes were
not investigated in depth.

## References

- R. Rubinstein, M. Zibulevsky, M. Elad. *Efficient Implementation of the K-SVD Algorithm
  using Batch Orthogonal Matching Pursuit*. Technical Report CS-2008-08, Technion, 2008.
  [PDF](https://csaws.cs.technion.ac.il/~ronrubin/Publications/KSVD-OMP-v2.pdf)
- SPAMS (SPArse Modeling Software): <https://thoth.inrialpes.fr/people/mairal/spams/>,
  <https://github.com/getspams/spams-python>
- scikit-learn `orthogonal_mp`:
  <https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.orthogonal_mp.html>

## License

[MIT](LICENSE) © Juan Manuel Perero
