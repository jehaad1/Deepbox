/**
 * @see {@link https://deepbox.dev/docs/ndarray-tensor | Deepbox documentation}
 */

import { type DType, DTypeError, type Shape, ShapeError } from "../../core";
import { promoteTypes } from "../../core/utils/dtype_utils";
import type { Tensor } from "../tensor/Tensor";

/** A tensor whose dtype is not `string`. */
export type NumericTensor = Tensor<Shape, Exclude<DType, "string">>;

/**
 * True for 0-d tensors holding one element (shape `[]`).
 *
 * Tensors of shape `[1]`, `[1, 1]`, ... are not scalars here; they take part in
 * ordinary broadcasting.
 */
export function isScalar(t: Tensor): boolean {
  return t.ndim === 0 && t.size === 1;
}

/**
 * Assert that a tensor has a numeric (non-string) dtype.
 *
 * @param t - Tensor to check
 * @param op - Operation name used in the error message
 * @throws {DTypeError} If the tensor has string dtype
 */
export function ensureNumericDType(
  t: Tensor,
  op: string
): asserts t is Tensor<Shape, Exclude<DType, "string">> {
  if (t.dtype === "string") {
    throw new DTypeError(`${op} is not defined for string dtype`);
  }
}

/**
 * Assert that two tensors share one dtype.
 *
 * Binary element-wise ops no longer need this because they promote their operands with
 * {@link promoteOperand}; it stays for callers that require identical dtypes.
 *
 * @throws {DTypeError} If the dtypes differ
 */
export function ensureSameDType(a: Tensor, b: Tensor): void {
  if (a.dtype !== b.dtype) {
    throw new DTypeError(`DType mismatch: ${a.dtype} vs ${b.dtype}`);
  }
}

/**
 * The first operand of a binary op in the common dtype of both (PyTorch-style promotion). Call it
 * twice, with the operands swapped, to convert both.
 *
 * `bool < uint8 < int32 < int64 < float16, bfloat16 < float32 < float64`; an operand that
 * already has the common dtype is returned as it is (no copy). Both operands must be
 * numeric, and a tensor that lives in device memory cannot be converted.
 *
 * @param a - Operand to convert
 * @param b - The other operand
 * @param op - Operation name used in the error message
 * @returns `a` with the common dtype
 * @throws {DTypeError} If either tensor has string dtype, or a tensor in device memory would
 *   need a dtype conversion
 *
 * @example
 * ```ts fragment
 * const x = promoteOperand(tensor([1, 2], { dtype: "int32" }), tensor([0.5, 1.5]), "add");
 * x.dtype; // "float32"
 * ```
 */
export function promoteOperand(a: Tensor, b: Tensor, op: string): NumericTensor {
  ensureNumericDType(a, op);
  ensureNumericDType(b, op);
  if (a.dtype === b.dtype) return a;
  const target = promoteTypes(a.dtype, b.dtype);
  if ((a.isDeviceTensor && a.dtype !== target) || (b.isDeviceTensor && b.dtype !== target)) {
    throw new DTypeError(
      `${op}: cannot promote dtype ${a.dtype} with ${b.dtype} for a tensor in device memory; ` +
        "move it to the CPU with `await t.cpu()` or give both operands the same dtype"
    );
  }
  const converted: Tensor = a.dtype === target ? a : a.astype(target);
  ensureNumericDType(converted, op);
  return converted;
}

/**
 * Assert that two tensors can be combined element-wise (either is a 0-d
 * scalar, or their shapes broadcast).
 *
 * @throws {ShapeError} If the shapes are not broadcast-compatible
 */
export function ensureBroadcastableScalar(a: Tensor, b: Tensor): void {
  if (!isScalar(a) && !isScalar(b) && !canBroadcast(a.shape, b.shape)) {
    throw ShapeError.mismatch(a.shape, b.shape, "broadcast");
  }
}

/**
 * Check whether two shapes are broadcast-compatible under NumPy rules: shapes
 * are aligned at the trailing axis and each pair of sizes must be equal or
 * contain a 1. A size-0 axis only pairs with 0 or 1.
 */
export function canBroadcast(shapeA: Shape, shapeB: Shape): boolean {
  // An axis that only one shape has fits every size.
  const shared = Math.min(shapeA.length, shapeB.length);
  for (let i = 0; i < shared; i++) {
    const dimA = shapeA[shapeA.length - 1 - i] ?? 1;
    const dimB = shapeB[shapeB.length - 1 - i] ?? 1;
    if (dimA !== dimB && dimA !== 1 && dimB !== 1) {
      return false;
    }
  }
  return true;
}

/**
 * Compute the broadcast result shape of two shapes under NumPy rules.
 *
 * @throws {ShapeError} If the shapes are not broadcast-compatible
 */
export function getBroadcastShape(shapeA: Shape, shapeB: Shape): Shape {
  const maxLen = Math.max(shapeA.length, shapeB.length);
  const result = new Array<number>(maxLen);
  for (let i = 0; i < maxLen; i++) {
    const dimA = shapeA[shapeA.length - 1 - i] ?? 1;
    const dimB = shapeB[shapeB.length - 1 - i] ?? 1;
    if (dimA === dimB || dimB === 1) {
      result[maxLen - 1 - i] = dimA;
    } else if (dimA === 1) {
      result[maxLen - 1 - i] = dimB;
    } else {
      throw ShapeError.mismatch(shapeA, shapeB, "broadcast");
    }
  }
  return result;
}

/**
 * Whether repeating the elements of `small` as a whole broadcasts them to `shape`: a scalar, the
 * same shape, or trailing axes as in `(..., C)` with `(C,)`.
 */
export function repeatsTo(small: Shape, shape: Shape): boolean {
  const lead = shape.length - small.length;
  if (lead < 0) return false;
  // Leading axes of size 1 repeat the data after them.
  let d = 0;
  while (d < small.length && small[d] === 1) d++;
  for (; d < small.length; d++) {
    if (small[d] !== shape[lead + d]) return false;
  }
  return true;
}

/** Distance in the data of `t` between neighbors on axis `d` of a shape with `rank` axes. */
function broadcastStep(t: Tensor, d: number, rank: number): number {
  const own = d - rank + t.ndim;
  return own < 0 || t.shape[own] === 1 ? 0 : (t.strides[own] as number);
}

/**
 * A part of an element-wise operation: `rows` rows of `n` elements, which go to the dense output
 * from index `to` on. Element `i` of row `r` reads the first operand at
 * `a + r * aRow + i * aStep`, and so on.
 */
export type BroadcastBlock = (
  rows: number,
  n: number,
  to: number,
  a: number,
  aRow: number,
  aStep: number,
  b: number,
  bRow: number,
  bStep: number,
  c: number,
  cRow: number,
  cStep: number
) => void;

/**
 * Walk operands that broadcast to `shape` in row-major order, in blocks that are as large as their
 * layouts allow. The loop over the elements of a block belongs to the operation, which saves a
 * call per element. Operands may be strided views; an axis of size 1 has step 0.
 */
export function broadcastBlocks(
  shape: Shape,
  a: Tensor,
  b: Tensor,
  block: BroadcastBlock,
  c: Tensor = b
): void {
  const rank = shape.length;
  let n = 1;
  let aStep = 0;
  let bStep = 0;
  let cStep = 0;
  let rows = 1;
  let aRow = 0;
  let bRow = 0;
  let cRow = 0;
  // The axes outside a block from the inside out: the size, the steps and the position on each.
  let outer: number[] | null = null;
  for (let d = rank - 1; d >= 0; d--) {
    const dim = shape[d] as number;
    if (dim === 0) return;
    if (dim === 1) continue;
    const aNext = broadcastStep(a, d, rank);
    const bNext = broadcastStep(b, d, rank);
    const cNext = broadcastStep(c, d, rank);
    if (rows === 1) {
      if (n === 1) {
        aStep = aNext;
        bStep = bNext;
        cStep = cNext;
      } else if (aNext !== aStep * n || bNext !== bStep * n || cNext !== cStep * n) {
        rows = dim;
        aRow = aNext;
        bRow = bNext;
        cRow = cNext;
        continue;
      }
      n *= dim;
    } else if (outer === null) {
      outer = [dim, aNext, bNext, cNext, 0];
    } else {
      outer.push(dim, aNext, bNext, cNext, 0);
    }
  }

  let aAt = a.offset;
  let bAt = b.offset;
  let cAt = c.offset;
  for (let to = 0; ; to += rows * n) {
    block(rows, n, to, aAt, aRow, aStep, bAt, bRow, bStep, cAt, cRow, cStep);
    if (outer === null) return;
    let k = 0;
    for (; k < outer.length; k += 5) {
      const dim = outer[k] as number;
      const at = (outer[k + 4] as number) + 1;
      // The last position goes back to the first one, and the next axis advances.
      const move = at < dim ? 1 : 1 - dim;
      aAt += (outer[k + 1] as number) * move;
      bAt += (outer[k + 2] as number) * move;
      cAt += (outer[k + 3] as number) * move;
      outer[k + 4] = at < dim ? at : 0;
      if (at < dim) break;
    }
    if (k >= outer.length) return;
  }
}

/**
 * Call `op` for every element of the broadcast shape of `a` and `b`, in row-major order, with the
 * offsets into both buffers and into a dense output. Operations on numbers use
 * {@link broadcastBlocks}, which has no call per element.
 */
export function broadcastApply(
  a: Tensor,
  b: Tensor,
  out: Tensor,
  op: (offA: number, offB: number, offOut: number) => void
): void {
  broadcastBlocks(out.shape, a, b, (rows, n, to, i, iRow, iStep, j, jRow, jStep) => {
    let at = to;
    for (let r = 0; r < rows; r++) {
      let p = i + r * iRow;
      let q = j + r * jRow;
      const end = at + n;
      for (; at < end; at++, p += iStep, q += jStep) op(p, q, at);
    }
  });
}
