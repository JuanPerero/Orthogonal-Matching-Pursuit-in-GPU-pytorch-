"""
ompingpu - Orthogonal Matching Pursuit optimizado para GPU
==========================================================

Implementación en lotes (batch) del algoritmo Orthogonal Matching Pursuit (OMP)
sobre PyTorch, con kernels CUDA propios para la actualización incremental de la
factorización de Cholesky.

Función principal:
- omp_batch: OMP para muchas señales, procesadas en lotes.

Funciones de bajo nivel:
- omp_v5_inv: un lote, actualizando la inversa de Cholesky (método por defecto).
- omp_v5_fb:  un lote, sustitución forward-backward (experimental).
- omp_v4:     versión anterior (obsoleta).
"""

__version__ = "0.3.0"
__author__ = "Juan Manuel Perero"

import torch

# Verificar disponibilidad de CUDA
CUDA_AVAILABLE = torch.cuda.is_available()

from .omp import (  # noqa: E402
    CUDA_EXTENSIONS_AVAILABLE,
    omp_batch,
    omp_v4,
    omp_v5_fb,
    omp_v5_inv,
    onlyinverse,
)

__all__ = [
    "omp_batch",
    "omp_v5_inv",
    "omp_v5_fb",
    "omp_v4",
    "onlyinverse",
    "get_info",
    "CUDA_AVAILABLE",
    "CUDA_EXTENSIONS_AVAILABLE",
    "__version__",
]


def get_info():
    """Información sobre la instalación (versiones, GPU y extensión CUDA)."""
    info = {
        "version": __version__,
        "pytorch_version": torch.__version__,
        "cuda_available": CUDA_AVAILABLE,
        "cuda_extensions_available": CUDA_EXTENSIONS_AVAILABLE,
    }
    if CUDA_AVAILABLE:
        info["cuda_version"] = torch.version.cuda
        info["gpu_count"] = torch.cuda.device_count()
        info["current_device"] = torch.cuda.current_device()
        info["device_name"] = torch.cuda.get_device_name(info["current_device"])
    return info
