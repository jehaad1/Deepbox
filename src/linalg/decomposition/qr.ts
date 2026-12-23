import { InvalidParameterError, ShapeError } from "../../core";
import type { Tensor } from "../../ndarray";
import { fromDenseMatrix2D, getDim, toDenseMatrix2D } from "../_internal";
import { Workspace } from "../_workspace";
import { extremeScaleFactor, normalizeScaled, scaledNorm } from "./hessenberg";

/**
 * QR decomposition.
 *
 * Factorizes matrix A into Q * R where Q is orthogonal and R is upper triangular.
 *
 * **Algorithm**: Householder reflections, with the sign convention of LAPACK
 * (and therefore NumPy): the reflection for column k maps it to
 * `-sign(x₀) * ‖x‖ * e₁`, and a column that is already zero below the diagonal
 * is left alone. As a result the diagonal of R is not necessarily positive.
 *
 * **Parameters**:
 * @param a - Input matrix of shape (M, N)
 * @param mode - Decomposition mode:
 *   - 'reduced' (default): Q has shape (M, K), R has shape (K, N) where K = min(M, N)
 *   - 'complete': Q has shape (M, M), R has shape (M, N)
 *
 * **Returns**: [Q, R]
 * - Q: Orthogonal matrix (Q^T * Q = I)
 * - R: Upper triangular matrix
 *
 * **Requirements**:
 * - Input must be 2D matrix
 *
 * **Properties**:
 * - A = Q @ R
 * - Q is orthogonal: Q^T @ Q = I
 * - R is upper triangular
 * - In 'reduced' mode only the first K columns of Q are formed, so the cost is
 *   O(M * N * K) rather than O(M²) memory for tall inputs.
 *
 * @example
 * ```ts
 * import { qr } from 'deepbox/linalg';
 * import { tensor } from 'deepbox/ndarray';
 *
 * const A = tensor([[12, -51, 4], [6, 167, -68], [-4, 24, -41]]);
 * const [Q, R] = qr(A);
 *
 * // Verify: A ≈ Q @ R
 * // Verify: Q is orthogonal (Q^T @ Q ≈ I)
 * ```
 *
 * @throws {ShapeError} If input is not 2D
 * @throws {DTypeError} If input has string or complex dtype
 * @throws {DataValidationError} If input contains non-finite values (NaN, Infinity)
 * @throws {InvalidParameterError} If mode is not 'reduced' or 'complete'
 *
 * @see {@link https://deepbox.dev/docs/linalg-decompositions | Deepbox Linear Algebra}
 * @see Golub & Van Loan, "Matrix Computations", Algorithm 5.2.1
 */
export function qr(a: Tensor, mode: "reduced" | "complete" = "reduced"): [Tensor, Tensor] {
  if (a.ndim !== 2) throw new ShapeError("Input must be 2D matrix");
  if (mode !== "reduced" && mode !== "complete") {
    throw new InvalidParameterError("mode must be 'reduced' or 'complete'", "mode", mode);
  }

  const m = getDim(a, 0, "qr()");
  const n = getDim(a, 1, "qr()");
  const minDim = Math.min(m, n);

  // R starts as a copy of A and is reduced in place.
  const { data: A_data } = toDenseMatrix2D(a, "qr()");
  const R = new Float64Array(A_data);
  // The reflector updates sum products of entries, which can overflow for entries near the
  // largest double. Q does not depend on a power-of-two scale, and R is rescaled at the end.
  const factor = extremeScaleFactor(R);
  if (factor !== 1) {
    for (let i = 0; i < R.length; i++) R[i] = (R[i] as number) / factor;
  }

  // Householder vectors (unit norm, H = I - 2 v vᵀ): vector k is row k of V, from element k on. A
  // column that needed no reflection has no vector.
  const qCols = mode === "complete" ? m : minDim;
  const sizeR = R.length;
  const work = new Workspace(sizeR + m * qCols + m * minDim + m + Math.max(n, m));
  const x = work.x;
  const q = sizeR;
  const V = q + m * qCols;
  const factors = V + m * minDim;
  const w = factors + m;
  x.set(R, 0);
  const v = new Float64Array(m);
  const reflected = new Uint8Array(minDim);

  /** A[k.., from..] -= 2 v (vᵀ A[k.., from..]) for the matrix at `a` and Householder vector k. */
  const reflect = (k: number, a: number, cols: number, from: number): void => {
    const row = V + k * m + k;
    for (let i = 0; i < m - k; i++) x[factors + i] = -2 * (x[row + i] as number);
    x.fill(0, w, w + cols - from);
    work.combine(row, a + k * cols + from, cols, m - k, cols - from, w);
    work.outer(factors, w, a + k * cols + from, cols, m - k, cols - from);
  };

  for (let k = 0; k < minDim; k++) {
    const len = m - k;
    let tailMax = 0;
    for (let i = 0; i < len; i++) {
      const val = x[(k + i) * n + k] as number;
      v[i] = val;
      if (i > 0 && Math.abs(val) > tailMax) tailMax = Math.abs(val);
    }
    // Entries below the diagonal are already zero: the reflector is the identity.
    if (tailMax === 0) continue;

    const x0 = v[0] as number;
    const normX = scaledNorm(v, len);
    // alpha = -sign(x0) * ||x|| avoids cancellation in x0 - alpha.
    const alpha = x0 >= 0 ? -normX : normX;
    v[0] = x0 - alpha;
    normalizeScaled(v, len);
    for (let i = 0; i < len; i++) x[V + k * m + k + i] = v[i] as number;
    reflected[k] = 1;
    reflect(k, 0, n, k + 1);

    // Column k is (alpha, 0, ..., 0) after the reflection.
    x[k * n + k] = alpha;
    for (let i = k + 1; i < m; i++) x[i * n + k] = 0;
  }

  // Q = H_0 H_1 ... H_{K-1} applied to the first qCols columns of the identity.
  // Accumulating backwards touches only columns k.. at step k, so reduced mode
  // never forms the full M x M matrix.
  x.fill(0, q, V);
  for (let i = 0; i < qCols; i++) x[q + i * qCols + i] = 1;
  for (let k = minDim - 1; k >= 0; k--) {
    if (reflected[k] !== 0) reflect(k, q, qCols, k);
  }
  R.set(x.subarray(0, sizeR));
  const Q = work.copy(q, m * qCols);

  if (factor !== 1) {
    for (let i = 0; i < R.length; i++) R[i] = (R[i] as number) * factor;
  }

  if (mode === "reduced") {
    // Extract first minDim rows of R.
    const R_reduced = R.slice(0, minDim * n);
    return [fromDenseMatrix2D(m, minDim, Q), fromDenseMatrix2D(minDim, n, R_reduced)];
  }

  // Complete mode: return full Q (m x m) and R (m x n)
  return [fromDenseMatrix2D(m, m, Q), fromDenseMatrix2D(m, n, R)];
}
