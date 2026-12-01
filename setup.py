"""Build script for the ompingpu CUDA extension.

Package metadata lives in pyproject.toml; this file only declares the compiled
extension, because CUDAExtension/BuildExtension need to run Python code.

Install (PyTorch with CUDA must already be installed in the environment):

    pip install --no-build-isolation .

Environment variables understood at build time:

    CUDA_HOME                 CUDA toolkit to use (default: auto-detected by PyTorch).
    TORCH_CUDA_ARCH_LIST      GPU architectures to compile for, e.g. "8.6" or "7.5;8.6;8.9".
                              Default: the GPUs visible at build time (PyTorch's behaviour).
    MAX_JOBS                  Parallel compilation jobs (ninja).
    OMPINGPU_FAST_MATH=1      Compile kernels with --use_fast_math (faster, less precise).
    OMPINGPU_SKIP_CUDA_BUILD=1
                              Install the Python package without compiling the CUDA
                              extension (e.g. CI or docs). The OMP functions will raise
                              a clear error when called.
"""

import os
import sys

from setuptools import setup


def _env_flag(name):
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def get_extensions():
    if _env_flag("OMPINGPU_SKIP_CUDA_BUILD"):
        print("ompingpu: OMPINGPU_SKIP_CUDA_BUILD set -> skipping the CUDA extension.")
        return [], {}

    try:
        import torch
        from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension
    except ImportError as err:
        if "pkg_resources" in str(err):
            # PyTorch < 2.2 hace `from pkg_resources import packaging`, que falla con
            # setuptools 70.x y con setuptools >= 82 (pkg_resources fue eliminado).
            sys.exit(
                "ompingpu: PyTorch is installed but torch.utils.cpp_extension could not be "
                f"imported ({err}).\n"
                "Your PyTorch version (< 2.2) needs an older setuptools. Run:\n"
                '    python -m pip install "setuptools>=71,<82"\n'
                "and then install ompingpu again with --no-build-isolation."
            )
        sys.exit(
            "ompingpu: PyTorch is required to build the CUDA extension, but it could not be "
            f"imported by the Python running the build:\n    {sys.executable}\n"
            f"    ImportError: {err}\n"
            "Install PyTorch with CUDA support in that environment first (https://pytorch.org), "
            "e.g. `python -m pip install torch --index-url https://download.pytorch.org/whl/cu130`, "
            "and then run:\n"
            "    python -m pip install --no-build-isolation .\n"
            "(--no-build-isolation makes pip use the PyTorch already installed in your "
            "environment instead of a temporary, possibly incompatible copy.)"
        )

    if torch.version.cuda is None:
        sys.exit(
            f"ompingpu: the installed PyTorch ({torch.__version__}, {sys.executable}) is a "
            "CPU-only build and cannot compile CUDA extensions. Install a CUDA build whose "
            "major CUDA version matches your nvcc, e.g.\n"
            "    python -m pip install torch --index-url https://download.pytorch.org/whl/cu130"
        )

    if CUDA_HOME is None:
        sys.exit(
            "ompingpu: CUDA toolkit not found (nvcc). Install a CUDA toolkit whose major "
            f"version matches your PyTorch build (torch.version.cuda = {torch.version.cuda}) "
            "and/or set CUDA_HOME.\n"
            "To install without the CUDA extension set OMPINGPU_SKIP_CUDA_BUILD=1."
        )

    nvcc_args = ["-O3"]
    if _env_flag("OMPINGPU_FAST_MATH"):
        nvcc_args.append("--use_fast_math")

    ext_modules = [
        CUDAExtension(
            name="ompingpu.cuda.inverse_omp",
            sources=[
                "ompingpu/cuda/inverse_omp.cpp",
                "ompingpu/cuda/step_cholesky_kernel.cu",
            ],
            extra_compile_args={"cxx": ["-O3"], "nvcc": nvcc_args},
        )
    ]
    return ext_modules, {"build_ext": BuildExtension}


ext_modules, cmdclass = get_extensions()

setup(ext_modules=ext_modules, cmdclass=cmdclass)
