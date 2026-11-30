"""Emulación en PyTorch (CPU) de los kernels CUDA de ``ompingpu/cuda/step_cholesky_kernel.cu``.

Reproduce la misma semántica que los kernels, incluida la aritmética de punteros
(un "hilo" por fila ``idx < M``, con offsets ``idx * fdim * fdim``, ``idx * fdim``, etc.),
de modo que la lógica de ``ompingpu/omp.py`` pueda probarse sin GPU.
Todas las funciones modifican sus argumentos *in place*, igual que los kernels.
"""


def step_cholesky(A, B):
    """Emula ``step_cholesky``: escribe la fila N-1 de la inversa de Cholesky.

    A: (M, N) última fila de L, ``[w, d]``.  B: (M, fdim, fdim) inversa ``L^{-1}`` (in place).
    """
    assert A.is_contiguous() and B.is_contiguous()
    M, N = A.shape
    d = A[:, N - 1]
    B[:M, N - 1, N - 1] = 1 / d
    for k in range(N - 1):
        s = (A[:, k:N - 1] * B[:M, k:N - 1, k]).sum(1)
        B[:M, N - 1, k] = -s / d
    return A.new_zeros(M, N)


def step_cholesky_w_forward(L, Bt):
    """Emula ``step_cholesky_w_forward``: resuelve ``L[:k,:k] w = b`` y escribe ``w`` en la fila k de L."""
    assert L.is_contiguous() and Bt.is_contiguous()
    M = L.size(0)
    step = Bt.size(1)
    b = Bt.reshape(-1)[: M * step].view(M, step)
    for i in range(step):
        s = (L[:, i, :i] * L[:, step, :i]).sum(1)
        L[:, step, i] = (b[:, i] - s) / L[:, i, i]


def step_fb_coeficients(A, Bv, C, D, step_iter):
    """Emula ``step_fb_coeficients``: forward incremental + backward completo.

    Igual que el kernel, escribe los coeficientes en las filas ``0..M-1`` de ``D``
    (puntero ``d_x + batch_idx * fdim``), con M = cantidad de señales activas.
    """
    M, fdim = A.size(0), A.size(1)
    step = step_iter
    L = A
    b = Bv.reshape(-1)[:M]                      # d_b + batch_idx
    f = C.view(-1)[: M * fdim].view(M, fdim)    # d_forw_step + batch_idx * fdim
    x = D.view(-1)[: M * fdim].view(M, fdim)    # d_x + batch_idx * fdim
    if step == 0:
        f[:, 0] = b / L[:, 0, 0]
    else:
        s = (L[:, step, :step] * f[:, :step]).sum(1)
        f[:, step] = (b - s) / L[:, step, step]
    for i in range(step, -1, -1):
        s = (L[:, i + 1:step + 1, i] * x[:, i + 1:step + 1]).sum(1)
        x[:, i] = (f[:, i] - s) / L[:, i, i]
