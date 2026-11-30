# Benchmarks

Benchmarks run by the author during development. They are not part of the
installable package; install the extra dependencies with
`pip install --no-build-isolation -e ".[benchmark]"`.

## Batch size (`batch_size/`)

`benchmark.ipynb` measures how `omp_batch` behaves as a function of `batch_size`
(3 repetitions per value) on random data:

| Parameter | Value |
|---|---|
| Signals | 500,000 |
| Signal length (`signal_dim`) | 1024 (`omp_batch_benchmark.csv`) / 512 (`omp_batch_benchmark512long.csv`) |
| Dictionary size (`n_atoms`) | 1024, unit-norm atoms |
| Non-zero coefficients (K) | 10 |
| dtype | float32 |

Results with `signal_dim = 1024` (`omp_batch_benchmark.csv`, figure `omp_batch_benchmark.png`):

| batch_size | Total time (s) | Throughput (signals/s) | Peak GPU memory (MB) |
|---:|---:|---:|---:|
| 50 | 136.3 | 3,669 | 7 |
| 500 | 16.4 | 30,471 | 35 |
| 1,000 | 11.2 | 44,682 | 66 |
| 5,000 | **8.5** | **59,116** | 308 |
| 10,000 | 8.8 | 56,908 | 611 |
| 50,000 | 10.1 | 49,637 | 3,018 |
| 100,000 | 13.0 | 38,477 | 6,023 |

Observations:

* The time per batch is roughly constant (~14 ms) up to ~250 signals, so small batches are
  dominated by fixed per-iteration overhead (most likely kernel launches and host
  synchronisations) rather than by computation.
* Peak memory grows linearly, about 60 KB per signal for `signal_dim = 1024`, K = 10.
  Most of it comes from gathering the selected atoms, a `(batch, K, signal_dim)` tensor
  used to update the residual.
* On a 12 GB GPU, `batch_size = 200000` ran out of memory; 100,000 is the practical limit
  for this configuration. A batch size of a few thousand is a good default.

`omp_batch_benchmark_2.csv` and `omp_batch_benchmark_1.png` are an additional run.

![Batch-size benchmark](batch_size/omp_batch_benchmark.png)

## v4 vs v5 (`omp_v4_vs_v5_results.csv`)

Comparison between the previous implementation (`omp_v4_original`) and the
memory-optimised v5 (`omp_v5_memoryimproved`, the basis of the current `omp_v5_inv`)
on 500 signals with K = 50.

| Function | Total time (s) | Time per signal (ms) | GPU memory (MB) |
|---|---:|---:|---:|
| `omp_v4_original` | 52.91 | 105.8 | 18.4 |
| `omp_v5_memoryimproved` | 5.84 | 11.7 | 25.3 |
