import warnings

import pytest
import torch

with warnings.catch_warnings():
    # Sin GPU la extensión no está compilada y el import emite un RuntimeWarning.
    warnings.simplefilter("ignore", RuntimeWarning)
    import ompingpu
    from ompingpu import omp as omp_module

import kernel_emulation

HAS_CUDA_EXTENSION = ompingpu.CUDA_EXTENSIONS_AVAILABLE and torch.cuda.is_available()

requires_cuda = pytest.mark.skipif(
    not HAS_CUDA_EXTENSION, reason="requiere GPU NVIDIA y la extensión CUDA compilada"
)


@pytest.fixture
def emulated_kernels(monkeypatch):
    """Reemplaza los kernels CUDA por su emulación en CPU (para correr sin GPU)."""
    monkeypatch.setattr(omp_module, "step_cholesky", kernel_emulation.step_cholesky)
    monkeypatch.setattr(omp_module, "step_cholesky_w_forward", kernel_emulation.step_cholesky_w_forward)
    monkeypatch.setattr(omp_module, "step_fb_coeficients", kernel_emulation.step_fb_coeficients)


def make_problem(signal_dim=64, n_atoms=128, n_signals=200, sparsity=5, noise=0.01,
                 zero_signals=(), dtype=torch.float64, device="cpu", seed=0):
    """Diccionario con átomos de norma 1 y señales sparse (+ ruido) por columnas."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(signal_dim, n_atoms, generator=g, dtype=torch.float64)
    X /= X.norm(dim=0, keepdim=True)
    Y = torch.zeros(signal_dim, n_signals, dtype=torch.float64)
    for j in range(n_signals):
        support = torch.randperm(n_atoms, generator=g)[:sparsity]
        coefs = torch.randn(sparsity, generator=g, dtype=torch.float64)
        coefs = coefs.sign() * (0.5 + coefs.abs())  # coeficientes bien separados de 0
        Y[:, j] = X[:, support] @ coefs
    Y += noise * torch.randn(Y.shape, generator=g, dtype=torch.float64)
    Y[:, list(zero_signals)] = 0
    return X.to(dtype=dtype, device=device), Y.to(dtype=dtype, device=device)


def sklearn_reference(X, Y, n_nonzero_coefs):
    """Coeficientes de sklearn con la misma orientación que ompingpu: (n_signals, n_atoms)."""
    from sklearn.linear_model import orthogonal_mp

    Xn = X.detach().cpu().double().numpy()
    Yn = Y.detach().cpu().double().numpy()
    ref = torch.zeros(Y.shape[1], X.shape[1], dtype=torch.float64)
    nonzero = Yn.any(axis=0)
    if nonzero.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coef = orthogonal_mp(Xn, Yn[:, nonzero], n_nonzero_coefs=n_nonzero_coefs, precompute=True)
        ref[torch.from_numpy(nonzero)] = torch.from_numpy(coef.reshape(X.shape[1], -1)).T
    return ref
