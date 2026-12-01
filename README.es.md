# ompingpu — Orthogonal Matching Pursuit en GPU (PyTorch + CUDA)

[English](README.md)

`ompingpu` es una implementación en lotes (batch) del algoritmo de codificación sparse
**Orthogonal Matching Pursuit (OMP)** para GPUs NVIDIA. Está escrita en PyTorch, con
kernels CUDA propios para la actualización incremental de Cholesky, y está pensada para
codificar cientos de miles de señales sobre un mismo diccionario.

Se desarrolló como equivalente en GPU de la función `omp` de la librería
[SPAMS](https://thoth.inrialpes.fr/people/mairal/spams/) (ver [Motivación](#motivación)).

> **Estado:** alfa (v0.3.0). La API todavía puede cambiar.

## Contenido

- [Características](#características)
- [Requisitos](#requisitos)
- [Instalación](#instalación)
- [Uso rápido](#uso-rápido)
- [API](#api)
- [Equivalencia con SPAMS y scikit-learn](#equivalencia-con-spams-y-scikit-learn)
- [Funcionamiento](#funcionamiento)
- [Benchmarks](#benchmarks)
- [Tests](#tests)
- [Limitaciones conocidas](#limitaciones-conocidas)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Motivación](#motivación)
- [Referencias](#referencias)
- [Licencia](#licencia)

## Características

- OMP para muchas señales a la vez, procesadas en lotes configurables para acotar la memoria de la GPU.
- OMP basado en Cholesky (siguiendo a Rubinstein et al., 2008): no se resuelve un problema de
  mínimos cuadrados desde cero, la factorización se actualiza agregando una fila por iteración.
- Dos estrategias de actualización:
  - `method="inv"` (por defecto, recomendado): mantiene la inversa del factor de Cholesky `L⁻¹`.
  - `method="fb"` (experimental): mantiene `L` y usa sustitución forward/backward incremental.
- Soporte para `float32` y `float64`.
- El resultado queda en la GPU como un `torch.Tensor` común.

## Requisitos

- Linux y una GPU NVIDIA.
- Python ≥ 3.9.
- [PyTorch](https://pytorch.org) con soporte CUDA, instalado **antes** que `ompingpu`.
- CUDA Toolkit (`nvcc`) con la misma versión **mayor** con la que se compiló PyTorch
  (`python -c "import torch; print(torch.version.cuda)"`).
- Un compilador de C++ compatible con tu `nvcc` (`gcc`/`g++`), por ejemplo
  `sudo apt install build-essential` o `conda install -c conda-forge gxx_linux-64 gcc_linux-64`.

## Instalación

El paquete incluye una extensión CUDA que se compila en tu máquina contra el PyTorch que ya
tenés instalado. Por eso hace falta `--no-build-isolation`: sin esa opción, pip compilaría en
un entorno temporal con otro PyTorch (o sin PyTorch).

```bash
# 1. Instalar PyTorch con CUDA (elegir el comando para tu sistema en https://pytorch.org)

# 2. Herramientas de compilación (ninja acelera mucho la compilación)
pip install -U pip wheel ninja
#    Solo si tu PyTorch es anterior a 2.2 (p. ej. 2.0.x / 2.1.x):
#    pip install "setuptools>=71,<82"

# 3a. Instalar directamente desde GitHub
pip install --no-build-isolation "git+https://github.com/JuanPerero/Orthogonal-Matching-Pursuit-in-GPU-pytorch-.git"

# 3b. ...o desde un clon local
git clone https://github.com/JuanPerero/Orthogonal-Matching-Pursuit-in-GPU-pytorch-.git
cd Orthogonal-Matching-Pursuit-in-GPU-pytorch-
pip install --no-build-isolation .

# Desarrollo (instalación editable + dependencias de tests)
pip install --no-build-isolation -e ".[test]"
```

Verificar la instalación:

```bash
python -c "import ompingpu, pprint; pprint.pprint(ompingpu.get_info())"
# 'cuda_extensions_available': True  -> los kernels CUDA se compilaron y cargaron
```

### Opciones de compilación

Variables de entorno que lee `setup.py` al instalar:

| Variable | Efecto |
|---|---|
| `CUDA_HOME` | Ruta del CUDA Toolkit, si no se detecta automáticamente. |
| `TORCH_CUDA_ARCH_LIST` | Arquitecturas de GPU para las que compilar, p. ej. `"8.6"` o `"7.5;8.6;8.9"`. Por defecto, las GPUs visibles durante la compilación. La tuya: `python -c "import torch; print(torch.cuda.get_device_capability())"`. |
| `MAX_JOBS` | Cantidad de trabajos de compilación en paralelo. |
| `OMPINGPU_FAST_MATH=1` | Compila los kernels con `--use_fast_math` (más rápido, menos preciso; desactivado por defecto). |
| `OMPINGPU_SKIP_CUDA_BUILD=1` | Instala el paquete Python sin compilar la extensión (CI, documentación). Las funciones OMP lanzan un error claro. |

Ejemplo: `TORCH_CUDA_ARCH_LIST="8.6" pip install --no-build-isolation .`

### Problemas frecuentes

| Mensaje | Causa / solución |
|---|---|
| `PyTorch is required to build the CUDA extension` | Falta `--no-build-isolation`, o PyTorch no está instalado para el Python que muestra el mensaje (p. ej. otro entorno de conda). Verificar con `python -c "import torch"` e instalar con `python -m pip ...` para que pip y Python coincidan. |
| `torch.utils.cpp_extension could not be imported (... pkg_resources ...)` | PyTorch < 2.2 necesita `pkg_resources`, que setuptools 70.x y ≥ 82 no incluyen. Ejecutar `python -m pip install "setuptools>=71,<82"`. |
| `... is a CPU-only build and cannot compile CUDA extensions` | Instalar una versión de PyTorch con CUDA (`--index-url https://download.pytorch.org/whl/cu130`, `cu126`, ...). |
| `CUDA toolkit not found (nvcc)` | Instalar un CUDA Toolkit que coincida con `torch.version.cuda` y/o definir `CUDA_HOME`. |
| `The detected CUDA version ... mismatches the version that was used to compile PyTorch` | `nvcc` y PyTorch usan versiones mayores de CUDA distintas; hay que igualarlas. |
| `no kernel image is available for execution on the device` | La extensión se compiló para otra arquitectura de GPU. Reinstalar con el `TORCH_CUDA_ARCH_LIST` correcto y `--force-reinstall --no-cache-dir`. |
| `cuda_extensions_available: False` al ejecutar desde la carpeta del repositorio | Python importa la carpeta de código fuente (sin el `.so` compilado) en lugar del paquete instalado. Usar instalación editable (`-e`) o ejecutar desde otra carpeta. |

## Uso rápido

```python
import torch
from ompingpu import omp_batch

device = "cuda"
signal_dim, n_atoms, n_signals, K = 256, 512, 100_000, 10

# Diccionario: un átomo por columna, cada uno con norma L2 igual a 1
D = torch.randn(signal_dim, n_atoms, device=device)
D /= D.norm(dim=0, keepdim=True)

# Señales: una por columna
Y = torch.randn(signal_dim, n_signals, device=device)

coefs = omp_batch(D, Y, n_nonzero_coefs=K, batch_size=5000)   # (n_signals, n_atoms)
Y_hat = D @ coefs.T                                            # aproximación de Y
```

## API

### `omp_batch(X, Y, n_nonzero_coefs, batch_size=20000, method="inv", **kwargs)`

Función principal. Para cada columna `y` de `Y` busca un vector `g` con a lo sumo
`n_nonzero_coefs` elementos no nulos tal que `y ≈ X @ g`.

| Argumento | Descripción |
|---|---|
| `X` | Diccionario, `torch.Tensor` de forma `(signal_dim, n_atoms)`. Las columnas (átomos) **deben tener norma L2 igual a 1**. |
| `Y` | Señales, `torch.Tensor` de forma `(signal_dim, n_signals)`, mismo dispositivo y dtype que `X` (`float32`/`float64`, en CUDA). |
| `n_nonzero_coefs` | Cantidad máxima de coeficientes no nulos por señal (K). |
| `batch_size` | Señales por lote. Controla el pico de memoria (ver [Benchmarks](#benchmarks)). |
| `method` | `"inv"` (por defecto) o `"fb"` (experimental). |
| `**kwargs` | Se pasan a la función de un lote, p. ej. `XTX` (matriz de Gram `X.T @ X` precalculada). `tol` se acepta pero todavía no se usa. |

Devuelve un tensor denso de forma `(n_signals, n_atoms)` en el mismo dispositivo: la fila `i`
contiene los coeficientes de `Y[:, i]`.

Una señal deja de agregar átomos antes de llegar a K si el átomo más correlacionado con su
residuo ya estaba seleccionado (p. ej. una señal nula o representada exactamente); sus
coeficientes restantes quedan en cero.

### Otras funciones

| Función | Descripción |
|---|---|
| `omp_v5_inv(X, y, XTX=None, n_nonzero_coefs=None, tol=1e-2, device=None)` | Un lote, método `inv` (la usa `omp_batch`). Sin validación de entradas. |
| `omp_v5_fb(...)` | Un lote, método `fb` (experimental). |
| `omp_v4(...)` | Implementación anterior. **Obsoleta**: falla cuando una señal termina antes de tiempo. |
| `get_info()` | Diccionario con versiones del paquete, PyTorch y CUDA, GPUs y si la extensión está cargada. |
| `CUDA_AVAILABLE`, `CUDA_EXTENSIONS_AVAILABLE` | Indicadores definidos al importar. |

## Equivalencia con SPAMS y scikit-learn

Ojo con los nombres de los argumentos: en `ompingpu`, `X` es el **diccionario**.

| | `ompingpu.omp_batch` | `spams.omp` | `sklearn.linear_model.orthogonal_mp` |
|---|---|---|---|
| Diccionario | `X`, `(signal_dim, n_atoms)` | `D`, `(m, p)` | `X`, `(n_samples, n_features)` |
| Señales | `Y`, `(signal_dim, n_signals)` | `X`, `(m, n)` | `y`, `(n_samples, n_targets)` |
| Sparsity | `n_nonzero_coefs` | `L` | `n_nonzero_coefs` |
| Error objetivo | todavía no disponible | `eps`, `lambda1` | `tol` |
| Salida | `torch.Tensor` denso `(n_signals, n_atoms)` | matriz sparse `(p, n)` | `ndarray` `(n_features, n_targets)` |

Para obtener la orientación de SPAMS/scikit-learn usar `coefs.T` (o `coefs.T.to_sparse()`).
Los tests verifican que `omp_batch` coincide con `sklearn.linear_model.orthogonal_mp`
(hasta `1e-10` en `float64`).

## Funcionamiento

Para cada lote de señales y cada iteración `k = 0 … K-1`:

1. Se correlacionan los residuos con el diccionario, `c = Xᵀ r`, y se elige, para cada señal,
   el átomo con mayor `|c|`. Si ya estaba seleccionado, esa señal termina.
2. Se actualiza el factor de Cholesky `L` de la matriz de Gram de los átomos seleccionados
   `G_I = X_Iᵀ X_I`: la nueva fila es `[wᵀ, √(1 − wᵀw)]`, con `L w = G_{I,nuevo}` (átomos de norma 1).
   - `inv`: `w = L⁻¹ G_{I,nuevo}` y el kernel CUDA `step_cholesky` agrega la nueva fila de
     `L⁻¹`. Coeficientes: `γ_I = L⁻ᵀ L⁻¹ (Xᵀy)_I`.
   - `fb`: el kernel `step_cholesky_w_forward` resuelve `L w = G_{I,nuevo}` por sustitución
     forward, y `step_fb_coeficients` resuelve `L Lᵀ γ_I = (Xᵀy)_I` reutilizando los pasos
     forward anteriores.
3. Se actualiza el residuo `r = y − X_I γ_I`.

Cada kernel usa un hilo CUDA por señal. Las señales que terminan se quitan de los buffers de
Cholesky, así los kernels solo procesan señales activas.

## Benchmarks

Con datos aleatorios (500.000 señales, `signal_dim = n_atoms = 1024`, K = 10, `float32`), el
mejor tiempo total se obtuvo con lotes de algunos miles de señales (~8,5 s, ~59.000
señales/s con `batch_size = 5000`). El pico de memoria de la GPU crece unos 60 KB por señal
del lote. En una GPU de 12 GB, lotes de 200.000 señales agotaron la memoria.

Ver [`benchmarks/`](benchmarks/README.md) para el notebook, los resultados y las figuras.

![Benchmark de batch size](benchmarks/batch_size/omp_batch_benchmark.png)

## Tests

```bash
pip install --no-build-isolation -e ".[test]"
pytest
```

- Los tests que necesitan GPU (marcados `cuda`) ejecutan los kernels reales y se saltean
  automáticamente si no hay GPU o la extensión no está compilada.
- El resto corre en cualquier máquina: `tests/kernel_emulation.py` reproduce los tres kernels
  CUDA en PyTorch sobre CPU, de modo que el algoritmo se puede comparar con scikit-learn sin
  GPU. Es lo que ejecuta el workflow de GitHub Actions.

## Limitaciones conocidas

- Los átomos deben tener norma L2 igual a 1; no se verifica.
- Solo se admite una cantidad fija de coeficientes no nulos (K). `tol` se acepta pero se
  ignora; todavía no hay corte por error residual (`eps` / `lambda1` de SPAMS).
- `method="fb"` da coeficientes incorrectos cuando alguna señal del lote termina antes de K
  átomos (registrado en un test `xfail`). Usar `method="inv"`.
- Solo tensores CUDA (sin alternativa en CPU), solo `float32`/`float64`.
- Los kernels se ejecutan en el dispositivo CUDA actual y en el stream por defecto. Con varias
  GPUs, llamar a `omp_batch` dentro de `with torch.cuda.device(X.device):`.
- Los errores de lanzamiento/ejecución CUDA dentro de la extensión se imprimen en lugar de
  lanzar una excepción (las verificaciones de entrada, como dispositivo o contigüidad, sí
  lanzan excepción).
- Los kernels usan offsets de 32 bits: `batch_size × K²` debe ser menor que 2³¹.

## Estructura del repositorio

```
.
├── ompingpu/                  # paquete Python
│   ├── __init__.py            # API pública, versión, get_info()
│   ├── omp.py                 # algoritmos OMP (omp_batch, omp_v5_inv, omp_v5_fb, omp_v4)
│   └── cuda/                  # extensión CUDA (se compila al instalar)
│       ├── inverse_omp.cpp    # bindings pybind11 y verificaciones
│       ├── inverse_omp.h
│       └── step_cholesky_kernel.cu
├── tests/                     # tests con pytest + emulación de los kernels en CPU
├── benchmarks/                # notebook y resultados de benchmarks (no se instala)
├── legacy/                    # primera versión (inverseOMP_v2), sin mantenimiento
├── pyproject.toml             # metadatos del paquete
├── setup.py                   # compilación de la extensión CUDA
├── CHANGELOG.md
└── LICENSE
```

## Motivación

El proyecto surgió como reemplazo en GPU de la función OMP de la librería SPAMS.
Experimentalmente se observaron ciertas inestabilidades al usarla: comparando paso a paso
los cálculos del algoritmo aparecieron eventuales diferencias numéricas y, en algunas
ejecuciones (por ejemplo en modo debug de Visual Studio Code), OMP de SPAMS devolvía matrices
llenas de ceros. No se investigaron en profundidad las causas.

## Referencias

- R. Rubinstein, M. Zibulevsky, M. Elad. *Efficient Implementation of the K-SVD Algorithm
  using Batch Orthogonal Matching Pursuit*. Technical Report CS-2008-08, Technion, 2008.
  [PDF](https://csaws.cs.technion.ac.il/~ronrubin/Publications/KSVD-OMP-v2.pdf)
- SPAMS (SPArse Modeling Software): <https://thoth.inrialpes.fr/people/mairal/spams/>,
  <https://github.com/getspams/spams-python>
- scikit-learn `orthogonal_mp`:
  <https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.orthogonal_mp.html>

## Licencia

[MIT](LICENSE) © Juan Manuel Perero
