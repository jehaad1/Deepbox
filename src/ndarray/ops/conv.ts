/**
 * @see {@link https://deepbox.dev/docs/ndarray-tensor | Deepbox documentation}
 */

import type { Shape } from "../../core";
import { DTypeError, dtypeToTypedArrayCtor, InvalidParameterError, ShapeError } from "../../core";
import { Tensor } from "../tensor/Tensor";
import { dispatchCol2im, dispatchIm2col } from "./device_dispatch";

function validateConvPair(
  name: "kernelSize" | "stride" | "padding",
  pair: readonly number[],
  minValue: number
): void {
  if (!Array.isArray(pair) || pair.length !== 2) {
    throw new InvalidParameterError(
      `${name} must be a pair [height, width]; received ${JSON.stringify(pair)}`,
      name,
      pair
    );
  }
  for (const [i, v] of pair.entries()) {
    if (!Number.isFinite(v) || !Number.isInteger(v) || v < minValue) {
      throw new InvalidParameterError(
        `${name}[${i}] must be an integer >= ${minValue}; received ${String(v)}`,
        name,
        pair
      );
    }
  }
}

/** Sizes of the sliding windows of one image. */
export type WindowPlan = {
  readonly channels: number;
  readonly height: number;
  readonly width: number;
  readonly kernel: readonly [number, number];
  readonly stride: readonly [number, number];
  readonly padding: readonly [number, number];
  readonly outH: number;
  readonly outW: number;
};

/** Channel, row and column strides of an image. */
type ImageStrides = readonly [number, number, number];

/**
 * Copy every window of one image to a row of `dst` (channels, then kernel rows and columns).
 * Positions in the padding are skipped, so `dst` must hold zeros there. The loop only copies
 * elements and serves int64 arrays too.
 */
export function gatherWindows(
  src: Float64Array | Float32Array,
  from: number,
  [sC, sY, sX]: ImageStrides,
  dst: Float64Array | Float32Array,
  to: number,
  { channels, height, width, kernel, stride, padding, outH, outW }: WindowPlan
): void {
  const [kH, kW] = kernel;
  const size = channels * kH * kW;
  for (let oh = 0; oh < outH; oh++) {
    const top = oh * stride[0] - padding[0];
    const last = Math.min(kH, height - top);
    for (let c = 0; c < channels; c++) {
      for (let kh = Math.max(0, -top); kh < last; kh++) {
        const row = from + c * sC + (top + kh) * sY;
        let at = to + oh * outW * size + (c * kH + kh) * kW;
        for (let ow = 0; ow < outW; ow++, at += size) {
          const left = ow * stride[1] - padding[1];
          const end = Math.min(kW, width - left);
          for (let kw = left < 0 ? -left : 0; kw < end; kw++) {
            dst[at + kw] = src[row + (left + kw) * sX] as number;
          }
        }
      }
    }
  }
}

/**
 * Adjoint of {@link gatherWindows}: add every window to its place in one row-major image. `sWin`
 * and `sEl` are the strides between windows and between the elements of a window.
 */
export function scatterWindows(
  src: Float64Array | Float32Array,
  from: number,
  sWin: number,
  sEl: number,
  dst: Float64Array | Float32Array,
  to: number,
  { channels, height, width, kernel, stride, padding, outH, outW }: WindowPlan
): void {
  const [kH, kW] = kernel;
  for (let c = 0; c < channels; c++) {
    for (let oh = 0; oh < outH; oh++) {
      const top = oh * stride[0] - padding[0];
      const last = Math.min(kH, height - top);
      for (let kh = Math.max(0, -top); kh < last; kh++) {
        const row = to + (c * height + top + kh) * width;
        let at = from + oh * outW * sWin + (c * kH + kh) * kW * sEl;
        for (let ow = 0; ow < outW; ow++, at += sWin) {
          const left = ow * stride[1] - padding[1];
          const end = Math.min(kW, width - left);
          for (let kw = left < 0 ? -left : 0; kw < end; kw++) {
            const o = row + left + kw;
            dst[o] = (dst[o] as number) + (src[at + kw * sEl] as number);
          }
        }
      }
    }
  }
}

/** Output spatial size of a sliding window, or an error if the kernel does not fit. */
function convOutputSize(
  op: string,
  height: number,
  width: number,
  kernelSize: readonly number[],
  stride: readonly number[],
  padding: readonly number[]
): [number, number] {
  const [kH, kW] = kernelSize as [number, number];
  const [sH, sW] = stride as [number, number];
  const [pH, pW] = padding as [number, number];
  const outH = Math.floor((height + 2 * pH - kH) / sH) + 1;
  const outW = Math.floor((width + 2 * pW - kW) / sW) + 1;
  if (outH <= 0 || outW <= 0) {
    throw new InvalidParameterError(
      `${op}: invalid output dimensions ${outH}x${outW}; kernel [${kH}, ${kW}] does not fit ` +
        `an input of ${height}x${width} with padding [${pH}, ${pW}]`,
      "output_dimensions",
      { outH, outW }
    );
  }
  return [outH, outW];
}

/**
 * Image to Column operation (im2col).
 *
 * Rearranges image blocks into columns. Positions that fall in the padding are
 * zero. The output keeps the input dtype.
 *
 * @param input - Input tensor of shape (batch, channels, height, width)
 * @param kernelSize - Size of the kernel [kH, kW]
 * @param stride - Stride [sH, sW]
 * @param padding - Padding [pH, pW]
 * @returns Output tensor of shape (batch, outH * outW, channels * kH * kW)
 * @throws {ShapeError} If `input` is not 4-D
 * @throws {DTypeError} If `input` has string dtype
 * @throws {InvalidParameterError} If a parameter is invalid or the kernel does not fit the input
 *
 * @example
 * ```ts
 * import { tensor, im2col } from 'deepbox/ndarray';
 *
 * const x = tensor([[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]]);   // (1, 1, 3, 3)
 * im2col(x, [2, 2], [1, 1], [0, 0]).shape;                    // [1, 4, 4]
 * ```
 */
export function im2col(
  input: Tensor,
  kernelSize: [number, number],
  stride: [number, number],
  padding: [number, number]
): Tensor {
  if (input.ndim !== 4) {
    throw new ShapeError(`im2col expects 4D input, got ${input.ndim}D`);
  }
  if (input.dtype === "string") {
    throw new DTypeError("im2col does not support string tensors");
  }

  validateConvPair("kernelSize", kernelSize, 1);
  validateConvPair("stride", stride, 1);
  validateConvPair("padding", padding, 0);

  const batch = input.shape[0] ?? 0;
  const channels = input.shape[1] ?? 0;
  const height = input.shape[2] ?? 0;
  const width = input.shape[3] ?? 0;

  const [kH, kW] = kernelSize;

  const [outH, outW] = convOutputSize("im2col", height, width, kernelSize, stride, padding);

  if (input.device !== "cpu") {
    const onDevice = dispatchIm2col(input, kernelSize, stride, padding);
    if (onDevice) return onDevice;
  }

  // Output shape: (batch, outH * outW, channels * kH * kW). This layout allows a
  // matmul with a (channels * kH * kW, out_channels) weight matrix.
  const colSize = channels * kH * kW;
  const outPixels = outH * outW;
  const outShape: Shape = [batch, outPixels, colSize];

  const inputData = input.data;
  if (Array.isArray(inputData)) {
    throw new DTypeError("im2col does not support string tensors");
  }
  const Ctor = dtypeToTypedArrayCtor(input.dtype);
  const outData = new Ctor(batch * outPixels * colSize);

  // The gather below only copies elements, so one loop serves every dtype. int64
  // data is a BigInt64Array on both sides; the `Float64Array` type is only used to
  // satisfy the compiler. Padding positions stay at the zero-initialized value.
  const src = inputData as Float64Array;
  const dst = outData as Float64Array;

  const [s0, s1, s2, s3] = input.strides as [number, number, number, number];
  const plan = { channels, height, width, kernel: kernelSize, stride, padding, outH, outW };
  for (let b = 0; b < batch; b++) {
    const from = input.offset + b * s0;
    gatherWindows(src, from, [s1, s2, s3], dst, b * outPixels * colSize, plan);
  }

  return Tensor.fromTypedArray({
    data: outData,
    shape: outShape,
    dtype: input.dtype,
    device: input.device,
  });
}

/**
 * Column to Image operation (col2im).
 *
 * Rearranges columns back into image blocks, summing values where windows
 * overlap. This is the adjoint of {@link im2col} and is used for gradients.
 * The output keeps the dtype of `cols`.
 *
 * @param cols - Column tensor of shape (batch, outH * outW, channels * kH * kW)
 * @param inputShape - Shape of the original image (batch, channels, height, width)
 * @param kernelSize - Size of the kernel [kH, kW]
 * @param stride - Stride [sH, sW]
 * @param padding - Padding [pH, pW]
 * @returns Gradient tensor of shape inputShape
 * @throws {ShapeError} If `cols` is not 3-D, `inputShape` does not have 4 entries, or the
 *   column shape does not match the geometry
 * @throws {DTypeError} If `cols` has string dtype
 * @throws {InvalidParameterError} If a parameter is invalid or the kernel does not fit the image
 */
export function col2im(
  cols: Tensor,
  inputShape: Shape,
  kernelSize: [number, number],
  stride: [number, number],
  padding: [number, number]
): Tensor {
  if (cols.ndim !== 3) {
    throw new ShapeError(`col2im expects 3D input, got ${cols.ndim}D`);
  }
  if (cols.dtype === "string") {
    throw new DTypeError("col2im does not support string tensors");
  }
  if (inputShape.length !== 4) {
    throw new ShapeError(`col2im expects inputShape of length 4, got ${inputShape.length}`);
  }
  for (const [i, d] of inputShape.entries()) {
    if (!Number.isInteger(d) || d < 0) {
      throw new InvalidParameterError(
        `inputShape[${i}] must be a non-negative integer; received ${String(d)}`,
        "inputShape",
        inputShape
      );
    }
  }

  validateConvPair("kernelSize", kernelSize, 1);
  validateConvPair("stride", stride, 1);
  validateConvPair("padding", padding, 0);

  const batch = inputShape[0] ?? 0;
  const channels = inputShape[1] ?? 0;
  const height = inputShape[2] ?? 0;
  const width = inputShape[3] ?? 0;

  const [kH, kW] = kernelSize;

  const [outH, outW] = convOutputSize("col2im", height, width, kernelSize, stride, padding);

  const colSize = channels * kH * kW;
  const outPixels = outH * outW;

  if (
    (cols.shape[0] ?? 0) !== batch ||
    (cols.shape[1] ?? 0) !== outPixels ||
    (cols.shape[2] ?? 0) !== colSize
  ) {
    throw new ShapeError(
      `col2im input shape mismatch: expected [${batch}, ${outPixels}, ${colSize}], got [${cols.shape}]`
    );
  }

  if (cols.device !== "cpu") {
    const onDevice = dispatchCol2im(cols, inputShape, kernelSize, stride, padding);
    if (onDevice) return onDevice;
  }

  const colsData = cols.data;
  if (Array.isArray(colsData)) {
    throw new DTypeError("col2im does not support string tensors");
  }
  const Ctor = dtypeToTypedArrayCtor(cols.dtype);
  const outData = new Ctor(batch * channels * height * width);

  // One accumulation loop serves every dtype; int64 data is a BigInt64Array on
  // both sides (BigInt + BigInt), the `Float64Array` type only satisfies the compiler.
  const src = colsData as Float64Array;
  const dst = outData as Float64Array;

  const [s0, s1, s2] = cols.strides as [number, number, number];
  const plan = { channels, height, width, kernel: kernelSize, stride, padding, outH, outW };
  for (let b = 0; b < batch; b++) {
    scatterWindows(src, cols.offset + b * s0, s1, s2, dst, b * channels * height * width, plan);
  }

  return Tensor.fromTypedArray({
    data: outData,
    shape: inputShape,
    dtype: cols.dtype,
    device: cols.device,
  });
}
