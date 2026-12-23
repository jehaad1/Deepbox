/**
 * @see {@link https://deepbox.dev/docs/ndarray-tensor | Deepbox documentation}
 */

import { type Axis, InvalidParameterError, normalizeAxes, ShapeError } from "../../core";
import type { Tensor } from "./Tensor";

/**
 * Remove single-dimensional entries from the shape.
 *
 * Returns a view of the tensor with all dimensions of size 1 removed.
 * If axis is specified, only removes dimensions at those positions.
 *
 * **Complexity**: O(ndim) - only manipulates shape metadata, no data copy
 *
 * **Parameters**:
 * @param t - Input tensor
 * @param axis - Axis to squeeze. If undefined, squeeze all axes of size 1
 *
 * **Returns**: Tensor with squeezed dimensions (view, no copy)
 *
 * @example
 * ```ts
 * import { squeeze, tensor } from 'deepbox/ndarray';
 *
 * const x = tensor([[[1], [2], [3]]]);  // shape: (1, 3, 1)
 * const y = squeeze(x);                  // shape: (3,)
 * const z = squeeze(x, 2);               // shape: (1, 3)
 * ```
 *
 * @throws {ShapeError} If an axis is specified and its dimension is not 1
 * @throws {InvalidParameterError} If an axis is out of range or listed twice
 *
 * @see {@link https://deepbox.dev/docs/ndarray-shape | Deepbox Shape & Indexing}
 */
export function squeeze(t: Tensor, axis?: Axis | readonly Axis[]): Tensor {
  // Without axes, every dimension of size 1 goes.
  const axes = axis === undefined ? null : normalizeAxes(axis, t.ndim);
  if (axes !== null) {
    for (const ax of axes) {
      if (t.shape[ax] !== 1) {
        throw new ShapeError(`Cannot squeeze axis ${ax} with dimension ${t.shape[ax]} (must be 1)`);
      }
    }
  }

  let ndim = 0;
  for (let i = 0; i < t.ndim; i++) if (axes === null ? t.shape[i] !== 1 : !axes.includes(i)) ndim++;
  const newShape = new Array<number>(ndim);
  const newStrides = new Array<number>(ndim);
  let to = 0;
  for (let i = 0; i < t.ndim; i++) {
    if (axes === null ? t.shape[i] === 1 : axes.includes(i)) continue;
    newShape[to] = t.shape[i] as number;
    newStrides[to++] = t.strides[i] as number;
  }
  return t.view(newShape, newStrides, t.offset);
}

/**
 * Expand the shape by inserting a new axis.
 *
 * Returns a view of the tensor with a new dimension of size 1 inserted
 * at the specified position.
 *
 * **Complexity**: O(ndim) - only manipulates shape metadata, no data copy
 *
 * **Parameters**:
 * @param t - Input tensor
 * @param axis - Position where new axis is placed (can be negative)
 *
 * **Returns**: Tensor with expanded dimensions (view, no copy)
 *
 * @example
 * ```ts
 * import { unsqueeze, tensor } from 'deepbox/ndarray';
 *
 * const x = tensor([1, 2, 3]);     // shape: (3,)
 * const y = unsqueeze(x, 0);       // shape: (1, 3)
 * const z = unsqueeze(x, 1);       // shape: (3, 1)
 * const w = unsqueeze(x, -1);      // shape: (3, 1)
 * ```
 *
 * @see {@link https://deepbox.dev/docs/ndarray-shape | Deepbox Shape & Indexing}
 */
export function unsqueeze(t: Tensor, axis: number): Tensor {
  if (!Number.isInteger(axis)) {
    throw new InvalidParameterError(`axis must be an integer; received ${axis}`, "axis", axis);
  }
  // New ndim will be one more than current
  const newNdim = t.ndim + 1;

  // Normalize negative axis
  // Allow axis from -newNdim to newNdim (inclusive)
  const normalizedAxis = axis < 0 ? newNdim + axis : axis;

  // Validate axis is in valid range [0, newNdim - 1] (i.e. 0..t.ndim)
  if (normalizedAxis < 0 || normalizedAxis >= newNdim) {
    throw new InvalidParameterError(
      `axis ${axis} is out of bounds for result with ${newNdim} dimensions`,
      "axis",
      axis
    );
  }

  const newShape = new Array<number>(newNdim);
  const newStrides = new Array<number>(newNdim);
  for (let i = 0; i < t.ndim; i++) {
    const to = i < normalizedAxis ? i : i + 1;
    newShape[to] = t.shape[i] as number;
    newStrides[to] = t.strides[i] as number;
  }
  newShape[normalizedAxis] = 1;
  // Any stride works for one element, but this one keeps a contiguous tensor contiguous.
  newStrides[normalizedAxis] =
    normalizedAxis < t.ndim ? (t.strides[normalizedAxis] ?? 0) * (t.shape[normalizedAxis] ?? 1) : 1;
  return t.view(newShape, newStrides, t.offset);
}

/**
 * Insert new axes of size 1 (NumPy `expand_dims`).
 *
 * With one axis this is {@link unsqueeze}. With a list, every axis is a position in the
 * result, which has `t.ndim + axis.length` dimensions, and each position gets a size-1
 * dimension. Negative axes count from the end of the result. The result is a view.
 *
 * @param t - Input tensor
 * @param axis - Position of the new axis, or a list of positions in the result
 * @returns View with the new axes
 * @throws {InvalidParameterError} If an axis is not an integer, is out of bounds for the
 *   result, or is listed twice
 *
 * @example
 * ```ts
 * import { expandDims, zeros } from 'deepbox/ndarray';
 *
 * expandDims(zeros([2, 3]), 0).shape;       // [1, 2, 3]
 * expandDims(zeros([2, 3]), [0, 3]).shape;  // [1, 2, 3, 1]
 * ```
 */
export function expandDims(t: Tensor, axis: number | readonly number[]): Tensor {
  if (typeof axis === "number") return unsqueeze(t, axis);
  const outNdim = t.ndim + axis.length;
  const normalized = axis.map((a) => {
    if (!Number.isInteger(a) || a < -outNdim || a >= outNdim) {
      throw new InvalidParameterError(
        `axis ${a} is out of bounds for result with ${outNdim} dimensions`,
        "axis",
        axis
      );
    }
    return a < 0 ? a + outNdim : a;
  });
  if (new Set(normalized).size !== normalized.length) {
    throw new InvalidParameterError(`axis contains a repeated axis: [${axis}]`, "axis", axis);
  }
  // Inserting in increasing order puts every size-1 axis at its final position.
  let out = t;
  for (const a of normalized.sort((x, y) => x - y)) out = unsqueeze(out, a);
  return out;
}
