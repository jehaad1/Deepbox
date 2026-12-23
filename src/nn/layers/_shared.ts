/**
 * Internal helpers shared by the layers: the automatic gradient tracking rule,
 * parameter dtype resolution and PyTorch-style uniform weight initialization.
 *
 * Nothing in this file is part of the public API.
 *
 * @module
 * @see {@link https://deepbox.dev/docs/nn-layers | Deepbox documentation}
 */

import {
  type Device,
  DeviceError,
  getConfig,
  InvalidParameterError,
  type TypedArray,
} from "../../core";
import { type AnyTensor, GradTensor } from "../../ndarray";
import { __isGradEnabled } from "../../ndarray/autograd/index";
import { readNumbers, requireNumericData } from "../../ndarray/ops/_internal";
import { Tensor } from "../../ndarray/tensor/Tensor";
import { __fillUniformSigned } from "../../random/random";

/** Floating point dtypes a layer can store its parameters in. */
export type LayerDType = "float32" | "float64";

/**
 * Whether gradient tracking is on (it is off inside `noGrad`).
 */
export function isGradEnabled(): boolean {
  return __isGradEnabled();
}

/**
 * Wrap a plain tensor as a leaf `GradTensor` that does not require gradients, so a layer
 * can run one `GradTensor` code path. A `GradTensor` is returned unchanged.
 */
export function toGradInput(x: AnyTensor): GradTensor {
  return GradTensor.isGradTensor(x) ? x : GradTensor.fromTensor(x, { requiresGrad: false });
}

/** True when none of `inputs` is a `GradTensor`. */
export function allPlain(...inputs: readonly AnyTensor[]): boolean {
  for (const input of inputs) {
    if (GradTensor.isGradTensor(input)) return false;
  }
  return true;
}

/**
 * Finish a layer's forward pass. The result is returned as a `GradTensor` when it tracks
 * gradients (a weight that requires grad was used and tracking is on) or when the caller
 * passed a `GradTensor`. Otherwise a plain input gets a plain `Tensor` back.
 *
 * @param out - Result computed on the `GradTensor` path
 * @param plainInput - Whether every input of the layer was a plain tensor
 */
export function settle(out: GradTensor, plainInput: boolean): AnyTensor {
  return plainInput && !out.requiresGrad ? out.tensor : out;
}

/**
 * Resolve the dtype option of a layer: `float32` or `float64`, or the global default
 * dtype (`float32` unless changed with `configure`) when it is not given.
 *
 * @throws {InvalidParameterError} If `dtype` is neither `float32` nor `float64`
 */
export function resolveLayerDtype(dtype: LayerDType | undefined): LayerDType {
  if (dtype === undefined) {
    return getConfig().defaultDtype === "float64" ? "float64" : "float32";
  }
  const resolved: string = dtype;
  if (resolved !== "float32" && resolved !== "float64") {
    throw new InvalidParameterError("dtype must be 'float32' or 'float64'", "dtype", dtype);
  }
  return resolved;
}

/**
 * Tensor of the given shape drawn from the uniform distribution `U(-bound, bound)`, using
 * the global generator (`manualSeed` makes it reproducible). This is PyTorch's default
 * initialization of Linear, Conv and recurrent layers with `bound = 1 / sqrt(fan)`.
 */
export function uniformTensor(
  shape: readonly number[],
  bound: number,
  options: { readonly dtype: LayerDType; readonly device?: Device }
): Tensor {
  let size = 1;
  for (const dim of shape) size *= dim;
  const data = options.dtype === "float64" ? new Float64Array(size) : new Float32Array(size);
  __fillUniformSigned(data, size, bound);
  return Tensor.fromTypedArray({
    data,
    shape: [...shape],
    dtype: options.dtype,
    device: options.device ?? getConfig().defaultDevice,
  });
}

/**
 * `input * 0` as a float tensor: integer and bool inputs become float32, like dropout does. The
 * result is zero everywhere (a non-finite input gives NaN, as in PyTorch) and has a zero gradient.
 */
export function zeroed(input: GradTensor): GradTensor {
  const dtype = input.dtype;
  const source =
    dtype === "float16" || dtype === "bfloat16" || dtype === "float32" || dtype === "float64"
      ? input
      : input.astype("float32");
  const sourceDtype = source.dtype;
  if (sourceDtype === "string") {
    throw new InvalidParameterError("dropout does not support string dtype", "input", sourceDtype);
  }
  return source.mul(GradTensor.scalar(0, { dtype: sourceDtype }));
}

/**
 * The elements of a host tensor in row-major order. The result can be the buffer of the tensor
 * itself, so callers must not write to it or keep it.
 *
 * @throws {DeviceError} If the tensor is stored on a device
 * @throws {DTypeError} If the tensor has string dtype
 */
export function hostNumbers(t: Tensor, context: string): Exclude<TypedArray, BigInt64Array> {
  if (t.isDeviceTensor) {
    throw new DeviceError(
      `This layer runs on the host and cannot read a tensor stored on device "${t.device}"; ` +
        "move it back with `await tensor.cpu()` first"
    );
  }
  requireNumericData(t.data, context);
  return readNumbers(t, context, false);
}

/** {@link hostNumbers} as a new float64 array, for layers that read it again in the backward pass. */
export function denseFloat64(t: Tensor, context: string): Float64Array {
  return new Float64Array(hostNumbers(t, context));
}
