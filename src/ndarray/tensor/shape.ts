/**
 * @see {@link https://deepbox.dev/docs/ndarray-tensor | Deepbox documentation}
 */

import { InvalidParameterError, type Shape, ShapeError } from "../../core";
import type { Tensor } from "./Tensor";

/**
 * Give a tensor a new shape with the same number of elements.
 *
 * Returns a view that shares memory with `t` when its layout is contiguous.
 * Otherwise (for example after `transpose`) the elements are copied into
 * row-major order first, so writes to the result do not affect `t`.
 *
 * @param t - Input tensor
 * @param rawShape - Target shape. One dimension may be `-1`, in which case it
 *   is inferred from the remaining dimensions.
 * @returns Tensor with shape `rawShape`
 * @throws {ShapeError} If the shape has more than one `-1`, `-1` cannot be
 *   inferred, or the element count does not match
 * @throws {DataValidationError} If a dimension is negative (other than a
 *   single `-1`), fractional or not finite
 *
 * @example
 * ```ts
 * import { tensor, reshape } from 'deepbox/ndarray';
 *
 * const x = tensor([[1, 2, 3], [4, 5, 6]]);
 * reshape(x, [3, 2]);   // [[1, 2], [3, 4], [5, 6]]
 * reshape(x, [-1]);     // [1, 2, 3, 4, 5, 6]
 * ```
 */
export function reshape(t: Tensor, rawShape: Shape): Tensor {
  // One implementation for both entry points: Tensor.reshape handles the -1
  // inference, device tensors, strings and the copy of non-contiguous views.
  return t.reshape(rawShape);
}

/**
 * Flatten a tensor to 1D in row-major order.
 *
 * Returns a view for contiguous input and a copy otherwise (see {@link reshape}).
 *
 * @param t - Input tensor
 * @returns 1D tensor with `t.size` elements
 */
export function flatten(t: Tensor): Tensor {
  return reshape(t, [t.size]);
}

/**
 * Transpose tensor dimensions.
 *
 * Reverses or permutes the axes of a tensor. The result is a view that shares
 * memory with the input.
 *
 * @param t - Input tensor
 * @param axes - Permutation of axes. If undefined, reverses all axes
 * @returns Transposed tensor (view)
 * @throws {ShapeError} If `axes` does not have one entry per dimension
 * @throws {InvalidParameterError} If `axes` contains a non-integer, an
 *   out-of-range axis or a duplicate
 *
 * @example
 * ```ts
 * import { transpose, tensor } from 'deepbox/ndarray';
 *
 * const x = tensor([[1, 2], [3, 4]]);  // shape: (2, 2)
 * const y = transpose(x);              // shape: (2, 2), values: [[1, 3], [2, 4]]
 *
 * const z = tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]);  // shape: (2, 2, 2)
 * const w = transpose(z, [2, 0, 1]);   // shape: (2, 2, 2), axes permuted
 * ```
 *
 * @see {@link https://deepbox.dev/docs/ndarray-shape | Deepbox Shape & Indexing}
 */
export function transpose(t: Tensor, axes?: readonly number[]): Tensor {
  const ndim = t.ndim;
  // Source axis of every result axis; the default reverses them.
  const order = axes === undefined ? null : normalizePermutation([...axes], ndim);
  const shape = new Array<number>(ndim);
  const strides = new Array<number>(ndim);
  for (let i = 0; i < ndim; i++) {
    const axis = order === null ? ndim - 1 - i : (order[i] as number);
    shape[i] = t.shape[axis] as number;
    strides[i] = t.strides[axis] as number;
  }
  return t.view(shape, strides, t.offset);
}

/** Replace negative axes in `axes`, which must name every axis exactly once. */
function normalizePermutation(axes: number[], ndim: number): number[] {
  if (axes.length !== ndim) {
    throw new ShapeError(`axes must have length ${ndim}, got ${axes.length}`);
  }
  for (let i = 0; i < ndim; i++) {
    const axis = axes[i] as number;
    if (!Number.isInteger(axis)) {
      throw new InvalidParameterError(`axes must be integers; received ${axis}`, "axes", axis);
    }
    const norm = axis < 0 ? ndim + axis : axis;
    if (norm < 0 || norm >= ndim) {
      throw new InvalidParameterError(
        `axis ${axis} out of range for ${ndim}D tensor`,
        "axes",
        axis
      );
    }
    // The axes before this one are normalized already.
    const first = axes.indexOf(norm);
    if (first >= 0 && first < i) {
      throw new InvalidParameterError(`duplicate axis ${axis}`, "axes", axis);
    }
    axes[i] = norm;
  }
  return axes;
}
