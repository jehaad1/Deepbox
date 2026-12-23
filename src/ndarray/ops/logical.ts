/**
 * Element-wise logical operations on tensors (`logicalAnd`, `logicalOr`, `logicalXor`,
 * `logicalNot`). Any non-zero value, including NaN, is true; the result is a bool tensor.
 * The two operands of a binary operation may have different numeric dtypes.
 *
 * @see {@link https://deepbox.dev/docs/ndarray-ops | Deepbox Tensor Operations}
 */

import {
  DTypeError,
  getBigIntElement,
  getNumericElement,
  type Shape,
  shapeToSize,
  type TypedArray,
} from "../../core";
import { logicalU8 } from "../../core/backend/cpu_simd";
import { isContiguous } from "../tensor/strides";
import { computeStrides, isBigIntArray, Tensor } from "../tensor/Tensor";
import { flatOffset, readNumbers, readNumericContiguous, shapesEqual } from "./_internal";
import {
  type BroadcastBlock,
  broadcastApply,
  broadcastBlocks,
  ensureBroadcastableScalar,
  getBroadcastShape,
  isScalar,
  repeatsTo,
} from "./broadcast";

function requireTypedArray(t: Tensor): TypedArray {
  if (t.dtype === "string" || Array.isArray(t.data)) {
    throw new DTypeError("logical operations are not implemented for string dtype");
  }
  return t.data;
}

function isTruthy(data: TypedArray, offset: number): boolean {
  if (isBigIntArray(data)) {
    return getBigIntElement(data, offset) !== 0n;
  }
  return getNumericElement(data, offset) !== 0;
}

type LogicalOp = "and" | "or" | "xor";

function applyLogical(op: LogicalOp, x: boolean, y: boolean): number {
  if (op === "and") return x && y ? 1 : 0;
  if (op === "or") return x || y ? 1 : 0;
  return x !== y ? 1 : 0;
}

/** The loop of a logical operation on numbers, one per operation. */
function logicalBlock(
  op: LogicalOp,
  x: Exclude<TypedArray, BigInt64Array>,
  y: Exclude<TypedArray, BigInt64Array>,
  out: Uint8Array
): BroadcastBlock {
  if (op === "and") {
    return (rows, n, to, i, iRow, iStep, j, jRow, jStep) => {
      let at = to;
      for (let r = 0; r < rows; r++) {
        let p = i + r * iRow;
        let q = j + r * jRow;
        const end = at + n;
        for (; at < end; at++, p += iStep, q += jStep) {
          out[at] = (x[p] as number) !== 0 && (y[q] as number) !== 0 ? 1 : 0;
        }
      }
    };
  }
  if (op === "or") {
    return (rows, n, to, i, iRow, iStep, j, jRow, jStep) => {
      let at = to;
      for (let r = 0; r < rows; r++) {
        let p = i + r * iRow;
        let q = j + r * jRow;
        const end = at + n;
        for (; at < end; at++, p += iStep, q += jStep) {
          out[at] = (x[p] as number) !== 0 || (y[q] as number) !== 0 ? 1 : 0;
        }
      }
    };
  }
  return (rows, n, to, i, iRow, iStep, j, jRow, jStep) => {
    let at = to;
    for (let r = 0; r < rows; r++) {
      let p = i + r * iRow;
      let q = j + r * jRow;
      const end = at + n;
      for (; at < end; at++, p += iStep, q += jStep) {
        out[at] = ((x[p] as number) !== 0) !== ((y[q] as number) !== 0) ? 1 : 0;
      }
    }
  };
}

/** Combine every number of `t` with one truth value. `out` starts as zeros. */
function logicalWithScalar(
  op: LogicalOp,
  scalar: boolean,
  t: Tensor,
  x: Exclude<TypedArray, BigInt64Array>,
  out: Uint8Array
): void {
  if (op === "and" && !scalar) return;
  if (op === "or" && scalar) {
    out.fill(1);
    return;
  }
  // What is left is the truth value of each number, or its opposite.
  const zero = op === "xor" && scalar ? 1 : 0;
  const other = 1 - zero;
  broadcastBlocks(t.shape, t, t, (rows, n, to, i, iRow, iStep) => {
    let at = to;
    for (let r = 0; r < rows; r++) {
      let p = i + r * iRow;
      const end = at + n;
      for (; at < end; at++, p += iStep) out[at] = (x[p] as number) === 0 ? zero : other;
    }
  });
}

function logicalBinary(a: Tensor, b: Tensor, op: LogicalOp): Tensor {
  if (a.dtype === "string" || b.dtype === "string") {
    throw new DTypeError("logical operations are not implemented for string dtype");
  }
  ensureBroadcastableScalar(a, b);

  const outShape: Shape = isScalar(a)
    ? b.shape
    : isScalar(b)
      ? a.shape
      : shapesEqual(a.shape, b.shape)
        ? a.shape.slice()
        : getBroadcastShape(a.shape, b.shape);
  const outSize = shapeToSize(outShape);
  if (
    outSize >= 256 &&
    a.dtype === "bool" &&
    b.dtype === "bool" &&
    repeatsTo(a.shape, outShape) &&
    repeatsTo(b.shape, outShape)
  ) {
    const fast = logicalU8(op, readNumbers(a, op) as Uint8Array, readNumbers(b, op) as Uint8Array);
    if (fast !== null) {
      return Tensor.fromTypedArray({
        data: fast,
        shape: outShape,
        dtype: "bool",
        device: a.device,
      });
    }
  }
  const out = new Uint8Array(outSize);
  const result = Tensor.fromTypedArray({
    data: out,
    shape: outShape,
    dtype: "bool",
    device: a.device,
  });

  const aData = requireTypedArray(a);
  const bData = requireTypedArray(b);

  if (!isBigIntArray(aData) && !isBigIntArray(bData)) {
    if (isScalar(a)) {
      logicalWithScalar(op, (aData[a.offset] as number) !== 0, b, bData, out);
    } else if (isScalar(b)) {
      logicalWithScalar(op, (bData[b.offset] as number) !== 0, a, aData, out);
    } else {
      broadcastBlocks(outShape, a, b, logicalBlock(op, aData, bData, out));
    }
    return result;
  }

  broadcastApply(a, b, result, (offA, offB, offOut) => {
    out[offOut] = applyLogical(op, isTruthy(aData, offA), isTruthy(bData, offB));
  });

  return result;
}

/**
 * Element-wise logical AND.
 *
 * Returns true (1) where both inputs are non-zero (truthy), false (0) otherwise.
 * Inputs broadcast against each other (NumPy rules).
 *
 * @param a - First input tensor
 * @param b - Second input tensor
 * @returns Boolean tensor with AND results
 * @throws {DTypeError} If an input has string dtype
 * @throws {ShapeError} If the shapes cannot be broadcast
 *
 * @example
 * ```ts
 * import { tensor, logicalAnd } from 'deepbox/ndarray';
 *
 * const a = tensor([1, 0, 1]);
 * const b = tensor([1, 1, 0]);
 * logicalAnd(a, b);  // tensor([1, 0, 0])
 * ```
 *
 * @see {@link https://deepbox.dev/docs/ndarray-ops | Deepbox Tensor Operations}
 */
export function logicalAnd(a: Tensor, b: Tensor): Tensor {
  return logicalBinary(a, b, "and");
}

/**
 * Element-wise logical OR.
 *
 * Returns true (1) where at least one input is non-zero (truthy).
 * Inputs broadcast against each other (NumPy rules).
 *
 * @param a - First input tensor
 * @param b - Second input tensor
 * @returns Boolean tensor with OR results
 * @throws {DTypeError} If an input has string dtype
 * @throws {ShapeError} If the shapes cannot be broadcast
 *
 * @example
 * ```ts
 * import { tensor, logicalOr } from 'deepbox/ndarray';
 *
 * const a = tensor([1, 0, 0]);
 * const b = tensor([1, 1, 0]);
 * logicalOr(a, b);  // tensor([1, 1, 0])
 * ```
 *
 * @see {@link https://deepbox.dev/docs/ndarray-ops | Deepbox Tensor Operations}
 */
export function logicalOr(a: Tensor, b: Tensor): Tensor {
  return logicalBinary(a, b, "or");
}

/**
 * Element-wise logical XOR (exclusive OR).
 *
 * Returns true (1) where exactly one input is non-zero (true but not both).
 * Inputs broadcast against each other (NumPy rules).
 *
 * @param a - First input tensor
 * @param b - Second input tensor
 * @returns Boolean tensor with XOR results
 * @throws {DTypeError} If an input has string dtype
 * @throws {ShapeError} If the shapes cannot be broadcast
 *
 * @example
 * ```ts
 * import { tensor, logicalXor } from 'deepbox/ndarray';
 *
 * const a = tensor([1, 0, 1, 0]);
 * const b = tensor([1, 1, 0, 0]);
 * logicalXor(a, b);  // tensor([0, 1, 1, 0])
 * ```
 *
 * @see {@link https://deepbox.dev/docs/ndarray-ops | Deepbox Tensor Operations}
 */
export function logicalXor(a: Tensor, b: Tensor): Tensor {
  return logicalBinary(a, b, "xor");
}

/**
 * Element-wise logical NOT.
 *
 * Returns true (1) for zero elements, false (0) for non-zero elements.
 * Inverts the truthiness of each element.
 *
 * @param t - Input tensor
 * @returns Boolean tensor with NOT results
 *
 * @example
 * ```ts
 * import { tensor, logicalNot } from 'deepbox/ndarray';
 *
 * const t = tensor([1, 0, 5, 0]);
 * logicalNot(t);  // tensor([0, 1, 0, 1])
 * ```
 *
 * @see {@link https://deepbox.dev/docs/ndarray-ops | Deepbox Tensor Operations}
 */
export function logicalNot(t: Tensor): Tensor {
  if (t.dtype === "string") {
    throw new DTypeError("logicalNot is not implemented for string dtype");
  }

  const out = new Uint8Array(t.size);
  const data = requireTypedArray(t);

  const src = readNumericContiguous(t);
  if (src) {
    // Invert: 0 becomes 1, non-zero becomes 0
    for (let i = 0; i < t.size; i++) {
      out[i] = (src[i] as number) === 0 ? 1 : 0;
    }
  } else {
    const logicalStrides = computeStrides(t.shape);
    const contiguous = isContiguous(t.shape, t.strides);
    for (let i = 0; i < t.size; i++) {
      const srcOffset = flatOffset(i, t.offset, contiguous, logicalStrides, t.strides);
      out[i] = isTruthy(data, srcOffset) ? 0 : 1;
    }
  }

  return Tensor.fromTypedArray({
    data: out,
    shape: t.shape,
    dtype: "bool",
    device: t.device,
  });
}
