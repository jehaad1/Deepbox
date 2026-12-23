/**
 * Fused kernels of the dense projections, layer normalization and the squared error, with the
 * helpers that they share with the convolutions.
 *
 * Each kernel is one graph node that replaces a chain of tensor operations. It does the same
 * operations in the same order and rounds after each of them, so results and gradients have the
 * same bits as the chain.
 *
 * @see {@link https://deepbox.dev/docs/nn-layers | Deepbox documentation}
 */

import { shapesEqual } from "../../core";
import { GradTensor, sum, Tensor } from "../../ndarray";
import { __accumulateNew, __isGradEnabled, __readGrad } from "../../ndarray/autograd/index";
import { multiplyFloats } from "../../ndarray/linalg/index";
import { readNumbers } from "../../ndarray/ops/_internal";
import { isContiguous } from "../../ndarray/tensor/strides";

const { fround } = Math;

export type Floats = Float32Array | Float64Array;

/**
 * Multiplications in one group of samples. It makes the setup of a product negligible, and it is
 * above the limits that decide between the kernels, so that groups round like the whole batch.
 */
export const GROUP_OPS = 2 ** 15;

/** A new array of the float type of `like`. */
export function floats(like: Floats, size: number): Floats {
  return like instanceof Float32Array ? new Float32Array(size) : new Float64Array(size);
}

/** The elements of a host float32 or float64 tensor in row-major order. Not to be written to. */
export function read(t: Tensor): Floats {
  return readNumbers(t, "nn") as Floats;
}

/** Whether all tensors are dense host tensors of this dtype with at least one element. */
export function allDense(dtype: string, ...tensors: ReadonlyArray<Tensor | undefined>): boolean {
  return tensors.every(
    (t) =>
      t === undefined ||
      (t.device === "cpu" && t.dtype === dtype && t.size > 0 && isContiguous(t.shape, t.strides))
  );
}

/**
 * Sum over the leading axes one after the other, with rounding in between, like the gradient of a
 * broadcast operand. Returns `values` itself when there is nothing to sum.
 */
export function sumLeading(values: Floats, axes: readonly number[]): Floats {
  let from = values;
  for (const n of axes) {
    if (n === 1) continue;
    const size = from.length / n;
    const total = new Float64Array(size);
    for (let at = 0; at < from.length; at += size) {
      for (let i = 0; i < size; i++) total[i] = (total[i] as number) + (from[at + i] as number);
    }
    from = floats(values, size);
    from.set(total);
  }
  return from;
}

/**
 * Weight gradient of `rows @ weight^T`: one product per sample, added up in float64.
 */
export class WeightGradient {
  private readonly products: Floats;
  private readonly total: Float64Array;

  /**
   * @param samples - Largest number of samples in one call of `add`
   * @param p - Rows of a sample
   * @param k - Columns of the weight
   * @param n - Rows of the weight
   */
  constructor(
    like: Floats,
    samples: number,
    private readonly p: number,
    private readonly k: number,
    private readonly n: number
  ) {
    this.products = floats(like, samples * k * n);
    this.total = new Float64Array(k * n);
  }

  /** Add `count` samples whose rows and gradients start at these positions. */
  add(rows: Floats, rowsAt: number, grads: Floats, gradsAt: number, count: number): void {
    const { products, total, p, k, n } = this;
    const strides = { aSM: 1, aSK: k, bSK: n, bSN: 1 };
    const a = Array.from({ length: count }, (_, i) => rowsAt + i * p * k);
    const b = a.map((_, i) => gradsAt + i * p * n);
    const size = k * n;
    multiplyFloats(rows, a, grads, b, strides, products.subarray(0, count * size), k, p, n);
    for (let at = 0; at < count * size; at += size) {
      for (let i = 0; i < size; i++) total[i] = (total[i] as number) + (products[at + i] as number);
    }
  }

  /**
   * Write the gradient to the rows of the weight and start again.
   *
   * @param single - Whether there was one sample only, which keeps a -0 that a sum would lose
   */
  finish(out: Floats, at: number, single: boolean): void {
    const { k, n } = this;
    const from = single ? this.products : this.total;
    for (let c = 0; c < n; c++) {
      for (let i = 0; i < k; i++) out[at + c * k + i] = from[i * n + c] as number;
    }
    this.total.fill(0);
  }
}

/**
 * `x @ weight^T + bias` for `x` of shape `(batch, rows, in)`, or null when the operands need the
 * general path.
 */
export function fusedProjection(
  x: GradTensor,
  weight: GradTensor,
  bias: GradTensor | undefined
): GradTensor | null {
  const [xT, wT] = [x.tensor, weight.tensor];
  const dtype = wT.dtype;
  if (dtype !== "float32" && dtype !== "float64") return null;
  if (!allDense(dtype, xT, wT, bias?.tensor)) return null;
  const [batch, p, k] = xT.shape as [number, number, number];
  const n = wT.shape[0] as number;
  const rows = batch * p;

  const w = read(wT);
  const out = floats(w, rows * n);
  multiplyFloats(read(xT), [0], w, [0], { aSM: k, aSK: 1, bSK: 1, bSN: k }, out, rows, k, n);
  if (bias) {
    const b = read(bias.tensor);
    for (let at = 0; at < out.length; at += n) {
      for (let j = 0; j < n; j++) out[at + j] = (out[at + j] as number) + (b[j] as number);
    }
  }

  const requiresGrad =
    __isGradEnabled() && (x.requiresGrad || weight.requiresGrad || Boolean(bias?.requiresGrad));
  const trainWeight = weight.requiresGrad;
  const wrap = (data: Floats, shape: readonly number[]) =>
    Tensor.fromTypedArray({ data, shape, dtype, device: "cpu" });
  const result: GradTensor = GradTensor.create({
    tensor: wrap(out, [batch, p, n]),
    requiresGrad,
    prev: requiresGrad ? [x, weight, ...(bias ? [bias] : [])] : [],
    backward: () => {
      const seed = __readGrad(result);
      if (!requiresGrad || seed === null) return;
      const go = read(seed);
      if (x.requiresGrad) {
        const gx = floats(go, xT.size);
        const strides = { aSM: n, aSK: 1, bSK: k, bSN: 1 };
        multiplyFloats(go, [0], read(wT), [0], strides, gx, rows, n, k);
        __accumulateNew(x, wrap(gx, xT.shape));
      }
      if (trainWeight) {
        const gw = floats(go, wT.size);
        const group = Math.min(batch, Math.ceil(GROUP_OPS / (p * k * n)));
        const sum = new WeightGradient(go, group, p, k, n);
        const values = read(xT);
        for (let i = 0; i < batch; i += group) {
          sum.add(values, i * p * k, go, i * p * n, Math.min(group, batch - i));
        }
        sum.finish(gw, 0, batch === 1);
        __accumulateNew(weight, wrap(gw, wT.shape));
      }
      if (bias?.requiresGrad) {
        const sums = sumLeading(go, [batch, p]);
        __accumulateNew(bias, wrap(sums === go ? go.slice() : sums, bias.shape));
      }
    },
  });
  return result;
}

/**
 * `(x - mean) / sqrt(variance + eps)` over the last `n` elements of each row, times `gamma` plus
 * `beta` when they are given. Returns null for anything but dense host float32 tensors.
 *
 * @param lead - Sizes of the axes before the normalized ones
 */
export function fusedNorm(
  x: GradTensor,
  lead: readonly number[],
  n: number,
  eps: number,
  gamma?: GradTensor,
  beta?: GradTensor
): GradTensor | null {
  if (n < 2 || !allDense("float32", x.tensor, gamma?.tensor, beta?.tensor)) return null;
  const xT = x.tensor;
  const rows = xT.size / n;
  const requiresGrad =
    __isGradEnabled() &&
    (x.requiresGrad || Boolean(gamma?.requiresGrad) || Boolean(beta?.requiresGrad));

  const out = new Float32Array(xT.size);
  // Kept for the backward pass: `x - mean`, and per row the variance plus eps and its root.
  const centered = requiresGrad ? new Float32Array(xT.size) : null;
  const scales = requiresGrad ? new Float32Array(2 * rows) : null;
  {
    const values = read(xT);
    const g = gamma ? read(gamma.tensor) : null;
    const b = beta ? read(beta.tensor) : null;
    const row = new Float32Array(n);
    const eps32 = fround(eps);
    for (let r = 0; r < rows; r++) {
      const at = r * n;
      let sum = 0;
      for (let j = 0; j < n; j++) sum += values[at + j] as number;
      const mean = fround(fround(sum) / n);
      let squares = 0;
      for (let j = 0; j < n; j++) {
        const c = fround((values[at + j] as number) - mean);
        row[j] = c;
        squares += fround(c * c);
      }
      const shifted = fround(fround(fround(squares) / n) + eps32);
      const root = fround(Math.sqrt(shifted));
      for (let j = 0; j < n; j++) out[at + j] = (row[j] as number) / root;
      if (g) for (let j = 0; j < n; j++) out[at + j] = (out[at + j] as number) * (g[j] as number);
      if (b) for (let j = 0; j < n; j++) out[at + j] = (out[at + j] as number) + (b[j] as number);
      if (centered && scales) {
        centered.set(row, at);
        scales[2 * r] = shifted;
        scales[2 * r + 1] = root;
      }
    }
  }

  const wrap = (data: Floats, shape: readonly number[]) =>
    Tensor.fromTypedArray({ data, shape, dtype: "float32", device: "cpu" });
  const result: GradTensor = GradTensor.create({
    tensor: wrap(out, xT.shape),
    requiresGrad,
    prev: requiresGrad ? [x, ...(gamma ? [gamma] : []), ...(beta ? [beta] : [])] : [],
    backward: () => {
      const seed = __readGrad(result);
      if (seed === null || centered === null || scales === null) return;
      const go = read(seed);
      const g = gamma ? read(gamma.tensor) : null;
      const gx = x.requiresGrad ? new Float32Array(xT.size) : null;
      // The gradient of gamma is a sum over the leading axes, the first of them in this loop.
      const first = lead.findIndex((size) => size > 1);
      const rest = first < 0 ? 1 : rows / (lead[first] as number);
      const gGamma = gamma?.requiresGrad ? new Float64Array(rest * n) : null;
      // A single value keeps its sign when it is -0, a sum of several loses it.
      if (first < 0) gGamma?.fill(-0);
      const upstream = new Float32Array(n);
      for (let r = 0; r < rows; r++) {
        const at = r * n;
        const shifted = scales[2 * r] as number;
        const root = scales[2 * r + 1] as number;
        if (gGamma) {
          const to = (r % rest) * n;
          for (let j = 0; j < n; j++) {
            const y = fround((centered[at + j] as number) / root);
            gGamma[to + j] = (gGamma[to + j] as number) + fround((go[at + j] as number) * y);
          }
        }
        if (gx === null) continue;
        let toRoot = 0;
        let toMean = 0;
        for (let j = 0; j < n; j++) {
          const u = g ? fround((go[at + j] as number) * (g[j] as number)) : (go[at + j] as number);
          const y = fround((centered[at + j] as number) / root);
          toRoot -= fround(u * fround(y / root));
          const direct = fround(u / root);
          upstream[j] = direct;
          toMean -= direct;
        }
        const toVariance = fround(fround(fround(toRoot) * 0.5) * fround(shifted ** -0.5));
        const toSquare = fround(fround(toVariance / n) * 2);
        let toCenter = 0;
        for (let j = 0; j < n; j++) {
          const c = fround(toSquare * (centered[at + j] as number));
          gx[at + j] = c;
          toCenter -= c;
        }
        // The mean is used twice: by the variance and by the output.
        const shiftA = fround(fround(toCenter) / n);
        const shiftB = fround(fround(toMean) / n);
        for (let j = 0; j < n; j++) {
          const a = fround((gx[at + j] as number) + shiftA);
          gx[at + j] = fround(a + (upstream[j] as number)) + shiftB;
        }
      }
      if (gx) __accumulateNew(x, wrap(gx, xT.shape));
      if (gamma && gGamma) {
        const sums = sumLeading(Float32Array.from(gGamma), lead.slice(first + 1));
        __accumulateNew(gamma, wrap(sums, gamma.shape));
      }
      if (beta?.requiresGrad) {
        const sums = sumLeading(go, lead);
        __accumulateNew(beta, wrap(sums === go ? go.slice() : sums, beta.shape));
      }
    },
  });
  return result;
}

/** Sum or mean of `(a - b)^2`, or null unless both are dense host tensors of one shape and float type. */
export function fusedSquaredError(
  a: GradTensor,
  b: GradTensor,
  reduction: "sum" | "mean"
): GradTensor | null {
  const [aT, bT] = [a.tensor, b.tensor];
  const dtype = aT.dtype;
  if (dtype !== "float32" && dtype !== "float64") return null;
  if (!shapesEqual(aT.shape, bT.shape) || !allDense(dtype, aT, bT)) return null;

  const wrap = (data: Floats, shape: readonly number[]) =>
    Tensor.fromTypedArray({ data, shape, dtype, device: "cpu" });
  const size = aT.size;
  const [x, y] = [read(aT), read(bT)];
  const diff = floats(x, size);
  const squares = floats(x, size);
  for (let i = 0; i < size; i++) {
    diff[i] = (x[i] as number) - (y[i] as number);
    squares[i] = (diff[i] as number) * (diff[i] as number);
  }
  const value = floats(x, 1);
  value[0] = Number(sum(wrap(squares, [size])).item());
  if (reduction === "mean") value[0] = (value[0] as number) / size;

  const requiresGrad = __isGradEnabled() && (a.requiresGrad || b.requiresGrad);
  const result: GradTensor = GradTensor.create({
    tensor: wrap(value, []),
    requiresGrad,
    prev: requiresGrad ? [a, b] : [],
    backward: () => {
      const seed = __readGrad(result);
      if (!requiresGrad || seed === null) return;
      const scale = floats(diff, 1);
      scale[0] = read(seed)[0] as number;
      if (reduction === "mean") scale[0] = (scale[0] as number) / size;
      const g = scale[0] as number;
      const grad = floats(diff, size);
      for (let i = 0; i < size; i++) {
        grad[i] = g * (diff[i] as number);
        grad[i] = 2 * (grad[i] as number);
      }
      const negated = b.requiresGrad ? grad.map((v) => -v) : null;
      if (a.requiresGrad) __accumulateNew(a, wrap(grad, aT.shape));
      if (negated) __accumulateNew(b, wrap(negated, bT.shape));
    },
  });
  return result;
}
