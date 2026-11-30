# Legacy code

Unmaintained code kept for reference. It is **not** part of the `ompingpu` package and is
not installed by `pip install .`.

## `inverseOMP_v2/` (December 2024)

First version of the project: a standalone PyTorch extension (`inverseOMPV2`) with the
`step_cholesky` kernel, plus the first Python OMP implementations.

| File | Content |
|---|---|
| `inverseOMPV2.cpp`, `inverseOMPV2.h` | pybind11 binding of `step_cholesky` |
| `step_cholesky_kernel.cu` | `step_cholesky` kernel and an unfinished `ForwBackKernel` |
| `setup.py` | Build script (hard-coded `/usr/local/cuda-11.8` paths) |
| `omp_function.py` | `omp_v3` |
| `old_functions.py` | `omp_v1`, `omp_v3_testing` |

Known limitations:

* It no longer compiles: `ForwBackKernel` in `step_cholesky_kernel.cu` is incomplete
  (undeclared variables, missing `;` and `}`). The forward-backward idea was finished in
  `ompingpu/cuda/step_cholesky_kernel.cu` (`IncrementalForwBack`).
* `omp_v3` ignores signals that finished early when updating `Linv` and uses a hard-coded
  atom limit (`256`).
* Data is not processed in batches, so GPU memory usage grows with the number of signals.

Compiled artifacts (`build/`, `dist/`, `*.egg-info`, `*.so`, `*.o`) that used to be
versioned in this folder were removed; they can be rebuilt from these sources if needed.
