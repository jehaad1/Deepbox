/**
 * Memory for matrix algorithms, with the loops that take most of their time.
 *
 * The loops run in the WASM accelerator where it is available, and in TypeScript otherwise. Both
 * do the same operations in the same order, so results have the same bits.
 *
 * @module linalg
 * @internal
 * @see {@link https://deepbox.dev/docs/linalg-decompositions | Matrix decompositions}
 */

import { type MatrixKernels, matrixMemory } from "../core/backend/cpu_simd";

/** Extra elements at the end of the accelerator's memory for intermediate sums. */
const SPARE = 4;

/**
 * One array `x` that holds every matrix and vector of an algorithm. All positions, lengths and
 * strides count elements of it. Only one workspace can be in use at a time.
 */
export class Workspace {
  /** The memory. Its contents are undefined at first. */
  readonly x: Float64Array;
  private readonly kernels: MatrixKernels | null;
  private readonly spare: number;

  constructor(size: number) {
    const memory = matrixMemory(size + SPARE);
    this.x = memory === null ? new Float64Array(size) : memory.x;
    this.kernels = memory === null ? null : memory.kernels;
    this.spare = size;
  }

  /** A copy of `length` elements. */
  copy(from: number, length: number): Float64Array {
    return this.x.slice(from, from + length);
  }

  /** `(x[p..], x[q..]) = (c x[p..] + s x[q..], c x[q..] - s x[p..])` for `n` elements. */
  rotate(p: number, q: number, n: number, c: number, s: number): void {
    if (this.kernels !== null) {
      this.kernels.rotate_f64(p * 8, q * 8, n, c, s);
      return;
    }
    const x = this.x;
    for (let i = 0; i < n; i++) {
      const y = x[p + i] as number;
      const z = x[q + i] as number;
      x[p + i] = y * c + z * s;
      x[q + i] = z * c - y * s;
    }
  }

  /** `out += v[i] * row i` for every row of the matrix at `a`. */
  combine(v: number, a: number, stride: number, rows: number, n: number, out: number): void {
    if (this.kernels !== null) {
      this.kernels.combine_f64(v * 8, a * 8, stride * 8, rows, n, out * 8);
      return;
    }
    const x = this.x;
    for (let i = 0; i < rows; i++) {
      const f = x[v + i] as number;
      const row = a + i * stride;
      for (let j = 0; j < n; j++) x[out + j] = (x[out + j] as number) + f * (x[row + j] as number);
    }
  }

  /** `row i += v[i] * w` for every row of the matrix at `a`. */
  outer(v: number, w: number, a: number, stride: number, rows: number, n: number): void {
    if (this.kernels !== null) {
      this.kernels.outer_f64(v * 8, w * 8, a * 8, stride * 8, rows, n);
      return;
    }
    const x = this.x;
    for (let i = 0; i < rows; i++) {
      const f = x[v + i] as number;
      const row = a + i * stride;
      for (let j = 0; j < n; j++) x[row + j] = (x[row + j] as number) + f * (x[w + j] as number);
    }
  }

  /** `out[i] = v . row i` for every row of the matrix at `a`. */
  dots(v: number, a: number, stride: number, rows: number, n: number, out: number): void {
    this.x.fill(0, out, out + rows);
    if (this.kernels !== null) {
      this.kernels.dots_f64(v * 8, a * 8, stride * 8, rows, n, out * 8);
      return;
    }
    const x = this.x;
    for (let i = 0; i < rows; i++) {
      const row = a + i * stride;
      let sum = 0;
      for (let j = 0; j < n; j++) sum += (x[v + j] as number) * (x[row + j] as number);
      x[out + i] = sum;
    }
  }

  /** `e = A d` for the symmetric matrix of order `n` whose lower triangle is at `a`. */
  symmetricProduct(a: number, stride: number, n: number, d: number, e: number): void {
    const { x, kernels, spare } = this;
    x.fill(0, e, e + n);
    for (let k = 0; k < n; k++) {
      const row = a + k * stride;
      const dk = x[d + k] as number;
      // Four rows at a time, and here the elements that these rows have to the right of them.
      const block = kernels !== null && (k | 3) < n ? k & -4 : 0;
      let sum = 0;
      if (kernels !== null && (k | 3) < n) {
        if (k === block) {
          kernels.symv4_f64(row * 8, stride * 8, k, d * 8, e * 8, spare * 8);
        }
        sum = x[spare + k - block] as number;
      }
      for (let j = block; j < k; j++) {
        const value = x[row + j] as number;
        sum += value * (x[d + j] as number);
        x[e + j] = (x[e + j] as number) + value * dk;
      }
      x[e + k] = sum + (x[row + k] as number) * dk;
    }
  }

  /** `A -= d eᵀ + e dᵀ` for the lower triangle of order `n` at `a`. */
  symmetricUpdate(a: number, stride: number, n: number, d: number, e: number): void {
    if (this.kernels !== null) {
      this.kernels.syr2_f64(a * 8, stride * 8, n, d * 8, e * 8);
      return;
    }
    const x = this.x;
    for (let k = 0; k < n; k++) {
      const row = a + k * stride;
      const dk = x[d + k] as number;
      const ek = x[e + k] as number;
      for (let j = 0; j <= k; j++) {
        x[row + j] = (x[row + j] as number) - dk * (x[e + j] as number) - ek * (x[d + j] as number);
      }
    }
  }

  /** For three rows in a row: `p = p0 row 0 + p1 row 1 + p2 row 2`, then `row i -= q[i] p`. */
  reflectRows(
    a: number,
    stride: number,
    n: number,
    p0: number,
    p1: number,
    p2: number,
    q0: number,
    q1: number,
    q2: number
  ): void {
    if (this.kernels !== null) {
      this.kernels.reflect3_rows_f64(a * 8, stride * 8, n, p0, p1, p2, q0, q1, q2);
      return;
    }
    const x = this.x;
    const b = a + stride;
    const c = b + stride;
    for (let j = 0; j < n; j++) {
      const p = p0 * (x[a + j] as number) + p1 * (x[b + j] as number) + p2 * (x[c + j] as number);
      x[a + j] = (x[a + j] as number) - p * q0;
      x[b + j] = (x[b + j] as number) - p * q1;
      x[c + j] = (x[c + j] as number) - p * q2;
    }
  }

  /** For three columns: `p = p0 column 0 + ...`, then `column i -= q[i] p` with `q[0] = 1`. */
  reflectColumns(
    a: number,
    stride: number,
    rows: number,
    p0: number,
    p1: number,
    p2: number,
    q1: number,
    q2: number
  ): void {
    const even = this.kernels === null ? 0 : rows & -2;
    this.kernels?.reflect3_columns_f64(a * 8, stride * 8, even, p0, p1, p2, q1, q2);
    const x = this.x;
    for (let i = even; i < rows; i++) {
      const at = a + i * stride;
      const p = p0 * (x[at] as number) + p1 * (x[at + 1] as number) + p2 * (x[at + 2] as number);
      x[at] = (x[at] as number) - p;
      x[at + 1] = (x[at + 1] as number) - p * q1;
      x[at + 2] = (x[at + 2] as number) - p * q2;
    }
  }
}

/** Write the transpose of the dense `rows` by `cols` matrix `A` to `out`, from `at` on. */
export function transposeInto(
  A: Float64Array,
  rows: number,
  cols: number,
  out: Float64Array,
  at = 0
): void {
  for (let i = 0; i < rows; i++) {
    for (let j = 0, to = at + i; j < cols; j++, to += rows) out[to] = A[i * cols + j] as number;
  }
}
