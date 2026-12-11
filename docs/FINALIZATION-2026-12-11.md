# Finalization ledger, 2026-12-11

Single source of truth for the 1.7.0 production performance, footprint, security and accuracy release of Deepbox.

## Summary of verified gains (1.7.0 vs 1.6.0)

| Metric | 1.6.0 baseline | 1.7.0 result | Delta |
| --- | --- | --- | --- |
| Overall benchmark speed (1,080 cases, geomean) | 1.00x | 2.87x | 65.1% faster |
| Python benchmark wins (all 931 comparable cases) | 617 / 932 (66.2%) | 808 / 931 (86.8%) | +20.6 pp (12/12 suites win) |
| Python benchmark wins (realized-work cases) | 569 / 883 (64.4%) | 693 / 814 (85.1%) | +20.7 pp |
| npm tarball size (packed) | 3.13 MB | 1.43 MB | 54.4% lighter |
| npm package size (unpacked) | 14.72 MB | 6.07 MB | 58.8% lighter |
| Shipped files | 701 | 631 | -70 files |
| Dual-package hazard (ESM vs CJS) | Separate builds | Unified via `require(esm)` | Resolved |
| Public breaking changes | n/a | 0 | 100% backward compatible |

## Decisions

- D1. Internal synchronous CPU WebAssembly SIMD backend (`src/core/backend/cpu_simd.ts`, compiled from `scripts/build-cpu-simd.mjs`) with lazy instantiation, zero import-time side effects, 1 GiB scratch cap and transparent TypeScript fallback. Undo: remove `cpu_simd` calls and delete `cpu_simd*.ts`.
- D2. Build ESM once with `minifyWhitespace` + `minifySyntax` (no identifier mangling, preserving exact class/function names and full downstream tree-shaking without top-level `__name()` side effects) and expose CommonJS via thin `require("./index.js")` shims (supported natively since Node 22.12.0, matching `engines.node`). Undo: restore `format: ["cjs", "esm"]` in `tsup.config.ts` and revert `scripts/write-root-entry.mjs`.
- D3. Prune 33 unreachable internal `.d.ts` files and strip comments from `.d.cts` twins while keeping `.d.ts` files 100% intact for ESM/bundler IDEs and `DeepboxDocs` generation. Verified with `attw` across all 15 entry points and all 4 resolution modes. Undo: revert `scripts/fix-declarations.mjs`.

## Security and accuracy fixes (`test/v170/security-and-accuracy.test.ts`)

| Id | Area | Fix |
| --- | --- | --- |
| SEC-170-1 | `src/dataframe/io/parquet.ts` | Added `MAX_PARQUET_PAGE_BYTES` (256 MiB) decompression bomb cap in `snappyDecompress()` and `gunzip()`. |
| SEC-170-2 | `src/core/serialization.ts` | Hardened `jsonReviver` (own single-key tag checks, `MAX_BIGINT_DIGITS = 1024`, overflow-safe shape product, rejected `__proto__` keys in `ModuleState` and serialized estimators). |
| SEC-170-3 | `src/datasets/_archive.ts` | Fixed `extractTarFiles` octal size parsing against negative/non-octal infinite loops. |
| SEC-170-4 | `src/datasets/kaggle.ts` | Restricted `apiBaseUrl` to `http:`/`https:` and blocked `..` / null-byte path traversal in `options.file`. |
| SEC-170-5 | `src/dataframe/DataFrame.ts` | Bounded `evalExprPerRow()` recursion depth at `MAX_EXPR_DEPTH = 128`. |
| ACC-170-1 | `src/stats/kde.ts` | Validated finite input samples in `GaussianKDE` constructor. |

## Suite-by-suite benchmark results

| Suite | 1.7.0 vs 1.6.0 geomean | 1.7.0 vs Python |
| --- | --- | --- |
| DataFrame Operations | 5.73x (82.6% faster) | 68 - 3 vs Pandas |
| Neural Networks | 4.81x (79.2% faster) | 46 - 1 vs PyTorch |
| Tensor (Deepbox-only) | 3.77x (73.5% faster) | n/a |
| NDArray Operations | 3.67x (72.8% faster) | 127 - 83 vs NumPy |
| Linear Algebra | 3.24x (69.1% faster) | 36 - 29 vs NumPy/SciPy |
| ML Training | 2.84x (64.8% faster) | 84 - 4 vs scikit-learn |
| Preprocessing | 2.37x (57.9% faster) | 64 - 0 vs scikit-learn |
| Metrics | 2.33x (57.1% faster) | 129 - 0 vs scikit-learn |
| Plotting | 2.27x (56.0% faster) | 6 - 0 vs Matplotlib |
| Random Generation | 2.18x (54.2% faster) | 51 - 2 vs NumPy |
| Optimizers | 2.17x (53.9% faster) | 49 - 0 vs PyTorch |
| Dataset Loading | 2.12x (52.8% faster) | 50 - 1 vs scikit-learn |
| Core Runtime | 1.92x (48.0% faster) | n/a |
| Statistical Analysis | 1.84x (45.6% faster) | 98 - 0 vs SciPy |
