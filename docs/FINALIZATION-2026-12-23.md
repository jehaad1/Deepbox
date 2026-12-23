# Finalization ledger, 2026-12-23

Single source of truth for the 1.8.0 correctness, security and performance release of Deepbox. The changelog describes each change for users. This file records the evidence and the decisions.

## Status

- Code, tests, examples and package checks: complete.
- Suite benchmarks against 1.7.0 and Python: not final. The first run was rejected because other programs were using the machine. `benchmarks/RESULTS.md` still describes 1.7.0 until a clean run replaces it.
- Not published yet.

## Summary (1.8.0 vs 1.7.0)

Measured on an Apple M5 Pro with Node.js 26.12.1, both versions alternating on the same machine.

| Metric | 1.7.0 | 1.8.0 | Change |
| --- | --- | --- | --- |
| Tests | n/a | 15,167 passed in 605 files, on Node.js 22.23.4, 24.22.1 and 26.12.1 | |
| Coverage (statements, branches, functions, lines) | n/a | 95.2%, 86.1%, 97.9%, 96.1% | |
| Public exports | 1,086 | 1,086 | None removed or renamed |
| npm tarball (packed) | 1,431,179 bytes | 1,379,199 bytes | 4% smaller |
| npm package (unpacked) | 6,088,580 bytes | 5,689,171 bytes | 7% smaller |
| Cold import of the root entry, median | 61.1 ms | 53.1 ms | About 10% faster over two runs |
| Heap per `add` of 100 elements | 1,018 bytes | 417 bytes | 59% less |
| Heap per training step, small multilayer perceptron | 54,246 bytes | 19,104 bytes | 65% less |
| Array memory per training step, same network | 550,656 bytes | 270,080 bytes | 51% less |
| Known vulnerabilities (`npm audit`) | n/a | 0 | |

## Training step, Adam, small networks (median time)

| Network | Speedup |
| --- | --- |
| Multilayer perceptron | 2.1x (1.6x by fastest sample) |
| Convolutional | 2.2x (2.6x by fastest sample) |
| Transformer block | 3.6x |
| `RNN` | 3.8x |
| `LSTM` | 4.6x |
| `GRU` | 5.9x |

## Linear algebra, 100 by 100 float64 (fastest sample)

| Function | Speedup |
| --- | --- |
| `qr` | 4.3x |
| `hessenberg` | 4.0x |
| `svd` | 3.9x |
| `lstsq` | 3.7x |
| `schur` | 3.3x |
| `eig`, `eigh` | 3.0x |
| `svdvals` | 3.0x |
| `pinv` | 2.6x |
| `det` | 2.0x |
| `inv` | 1.6x |
| `solve`, `cholesky` | 1.3x |
| `lu`, `slogdet` | 1.2x |

## Goals that were not met

- The package was meant to be 10% smaller. It is 4% smaller to download and 7% smaller on disk.
- Peak memory while training was meant to drop by 30%. Only `RNN` reached that. The others dropped by 13% to 28%, and the small convolutional network uses 4% more.
- `svd` uses about the same heap memory as before (11,008 to 12,200 bytes for a 60 by 60 matrix).
- Large matrix products are still slower than NumPy, which uses Apple's matrix coprocessor. JavaScript cannot reach it.

## Accuracy

- Linear algebra results are the same bits as in 1.7.0, except that a zero in the factors of `lu` can have the other sign.
- Support vector, neighbor and outlier models give identical results to 1.7.0.
- float32 `RNN`, `LSTM` and `GRU` gradients differ from 1.7.0 by at most 5.5e-7. Compared with float64, the average error is lower than in 1.7.0.
- Seeded random sequences do not change.

## Decisions

- D1. The more accurate float32 math functions change the last digits of some results. Accepted, and listed under "Upgrading from 1.7".
- D2. Damaged tar archives raise `DataValidationError` instead of returning part of the data.
- D3. Browser downloads in `readCsv` and `readJson` stop at 1 GB or 10 minutes. `maxBytes` and `timeout` change that.
- D4. The Kaggle `apiBaseUrl` must use https, except on the same machine, because the API key is sent to it.
- D5. `flip` keeps returning a copy. A view would be faster but would change what happens when the result is written to.
- D6. Tensors stay in JavaScript memory, not WebAssembly memory, so JavaScript still frees them automatically.
- D7. Security fixes go to 1.8, 1.7 and 1.6.
- D8. Benchmarks time the same work on both sides, even where that lowers the number of wins.
- D9. Matrix products use one set of kernels for x86 processors, which have 16 vector registers, and one for ARM, which has 32. Both give the same bits, and a test checks that. The x86 loops check for the end after every term. Without that, the compiler of Node.js 22 made them up to 1.5 times slower than in 1.7.0.
- D10. Neighbor searches stop early only where a sample of the queries shows that it pays off, so clustered or sorted data is about as fast as in 1.7.0 and spread out data is faster.
