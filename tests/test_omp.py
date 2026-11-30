import pytest
import torch

import ompingpu
from conftest import make_problem, requires_cuda, sklearn_reference

K = 8  # coeficientes no nulos en las pruebas sobre CPU
ZERO_SIGNALS = list(range(0, 200, 25))  # señales nulas -> terminan antes de K átomos


# ---------------------------------------------------------------------------
# Lógica del algoritmo con los kernels emulados en CPU (no requiere GPU)
# ---------------------------------------------------------------------------

@pytest.mark.usefixtures("emulated_kernels")
class TestEmulatedKernels:

    def test_inv_matches_sklearn(self):
        X, Y = make_problem()
        out = ompingpu.omp_batch(X, Y, K, method="inv")
        torch.testing.assert_close(out, sklearn_reference(X, Y, K), atol=1e-10, rtol=0)

    def test_inv_early_termination(self):
        """Regresión: una señal que termina antes de K átomos no debe afectar al resto del lote."""
        X, Y = make_problem(zero_signals=ZERO_SIGNALS)
        out = ompingpu.omp_batch(X, Y, K, method="inv")
        torch.testing.assert_close(out, sklearn_reference(X, Y, K), atol=1e-10, rtol=0)
        assert out[ZERO_SIGNALS].abs().max() == 0

    def test_inv_float32(self):
        X, Y = make_problem(sparsity=5, noise=0.0, dtype=torch.float32)
        out = ompingpu.omp_batch(X, Y, 5, method="inv")
        torch.testing.assert_close(out.double(), sklearn_reference(X, Y, 5), atol=1e-4, rtol=0)

    def test_fb_matches_sklearn(self):
        X, Y = make_problem()
        out = ompingpu.omp_batch(X, Y, K, method="fb")
        torch.testing.assert_close(out, sklearn_reference(X, Y, K), atol=1e-10, rtol=0)

    @pytest.mark.xfail(strict=True, reason="Limitación conocida de method='fb' con terminación temprana")
    def test_fb_early_termination(self):
        X, Y = make_problem(zero_signals=ZERO_SIGNALS)
        out = ompingpu.omp_batch(X, Y, K, method="fb")
        torch.testing.assert_close(out, sklearn_reference(X, Y, K), atol=1e-10, rtol=0)

    @pytest.mark.parametrize("batch_size", [1, 7, 64, 10_000])
    def test_batch_size_does_not_change_result(self, batch_size):
        X, Y = make_problem(zero_signals=ZERO_SIGNALS)
        full = ompingpu.omp_batch(X, Y, K, batch_size=Y.shape[1])
        out = ompingpu.omp_batch(X, Y, K, batch_size=batch_size)
        torch.testing.assert_close(out, full, atol=1e-12, rtol=0)

    def test_output_shape_and_sparsity(self):
        X, Y = make_problem(n_signals=50)
        out = ompingpu.omp_batch(X, Y, K)
        assert out.shape == (Y.shape[1], X.shape[1])
        assert out.dtype == Y.dtype
        assert int((out != 0).sum(dim=1).max()) <= K

    def test_precomputed_gram(self):
        X, Y = make_problem(n_signals=50)
        out = ompingpu.omp_batch(X, Y, K, XTX=X.T @ X)
        torch.testing.assert_close(out, ompingpu.omp_batch(X, Y, K))


# ---------------------------------------------------------------------------
# Validación de entradas (no requiere GPU: falla antes de llamar a los kernels)
# ---------------------------------------------------------------------------

def _bad_inputs():
    X, Y = make_problem(n_signals=4)
    return [
        ((X.numpy(), Y, K), {}, TypeError),
        ((X, Y.numpy(), K), {}, TypeError),
        ((X[0], Y, K), {}, ValueError),
        ((X, Y[:-1], K), {}, ValueError),
        ((X, Y.float(), K), {}, TypeError),
        ((X.half(), Y.half(), K), {}, TypeError),
        ((X, Y, 0), {}, ValueError),
        ((X, Y, 2.5), {}, ValueError),
        ((X, Y, K), {"batch_size": 0}, ValueError),
        ((X, Y[:, :0], K), {}, ValueError),
        ((X, Y, K), {"method": "chol"}, ValueError),
    ]


@pytest.mark.parametrize("args, kwargs, exc", _bad_inputs())
def test_input_validation(args, kwargs, exc):
    with pytest.raises(exc):
        ompingpu.omp_batch(*args, **kwargs)


@pytest.mark.skipif(ompingpu.CUDA_EXTENSIONS_AVAILABLE, reason="la extensión CUDA está instalada")
def test_missing_extension_gives_clear_error():
    X, Y = make_problem(n_signals=4)
    with pytest.raises(RuntimeError, match="extensión CUDA"):
        ompingpu.omp_batch(X, Y, K)


def test_get_info():
    info = ompingpu.get_info()
    assert info["version"] == ompingpu.__version__
    assert "cuda_extensions_available" in info


# ---------------------------------------------------------------------------
# Kernels CUDA reales (se saltean si no hay GPU o la extensión no está compilada)
# ---------------------------------------------------------------------------

@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("dtype, atol", [(torch.float64, 1e-10), (torch.float32, 1e-4)])
def test_cuda_inv_matches_sklearn(dtype, atol):
    X, Y = make_problem(sparsity=5, noise=0.0, zero_signals=ZERO_SIGNALS, dtype=dtype, device="cuda")
    out = ompingpu.omp_batch(X, Y, 5, method="inv", batch_size=64)
    assert out.is_cuda
    torch.testing.assert_close(out.double().cpu(), sklearn_reference(X, Y, 5), atol=atol, rtol=0)


@requires_cuda
@pytest.mark.cuda
def test_cuda_inv_with_noise_and_extra_atoms():
    X, Y = make_problem(zero_signals=ZERO_SIGNALS, device="cuda")
    out = ompingpu.omp_batch(X, Y, K, method="inv")
    torch.testing.assert_close(out.cpu(), sklearn_reference(X, Y, K), atol=1e-10, rtol=0)


@requires_cuda
@pytest.mark.cuda
def test_cuda_fb_without_early_termination():
    X, Y = make_problem(device="cuda")
    out = ompingpu.omp_batch(X, Y, K, method="fb")
    torch.testing.assert_close(out.cpu(), sklearn_reference(X, Y, K), atol=1e-10, rtol=0)
