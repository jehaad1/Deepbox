/**
 * Fused kernel of the 1-D and 2-D convolutions.
 *
 * One graph node covers the window copy, the matrix product, the layout change and the bias. The
 * images go through in small groups that share their work arrays, so the memory for a batch
 * does not grow with the size of the kernel, except for the windows that the weight gradient
 * needs. The products, the order of the sums and the rounding are those of the separate
 * operations, so results and gradients have the same bits.
 *
 * @see {@link https://deepbox.dev/docs/nn-layers | Deepbox documentation}
 */

import { GradTensor, Tensor } from "../../ndarray";
import { __accumulateNew, __isGradEnabled, __readGrad } from "../../ndarray/autograd/index";
import { multiplyFloats } from "../../ndarray/linalg/index";
import { readNumbers } from "../../ndarray/ops/_internal";
import { gatherWindows, scatterWindows, type WindowPlan } from "../../ndarray/ops/conv";
import { isContiguous } from "../../ndarray/tensor/strides";

type Floats = Float32Array | Float64Array;

/**
 * Multiplications in one group of images. It makes the setup of a product negligible, and it is
 * above the limits that decide between the kernels, so that groups round like the whole batch.
 */
const GROUP_OPS = 2 ** 15;

function floats(like: Floats, size: number): Floats {
  return like instanceof Float32Array ? new Float32Array(size) : new Float64Array(size);
}

function read(t: Tensor): Floats {
  return readNumbers(t, "conv") as Floats;
}

/**
 * Sum `(batch, channels, height, width)` over all axes but the channels, one axis after the
 * other with rounding in between, like the gradient of a broadcast bias.
 */
function channelSums(g: Floats, batch: number, channels: number, h: number, w: number): Floats {
  let from = g;
  let size = channels * h * w;
  if (batch > 1) {
    const total = new Float64Array(size);
    for (let at = 0; at < g.length; at += size) {
      for (let i = 0; i < size; i++) total[i] = (total[i] as number) + (g[at + i] as number);
    }
    from = floats(g, size);
    from.set(total);
  }
  for (const [n, inner] of [
    [h, w],
    [w, 1],
  ] as const) {
    size /= n;
    if (n === 1) continue;
    const next = floats(g, size);
    for (let i = 0; i < size; i++) {
      const at = Math.floor(i / inner) * n * inner + (i % inner);
      let sum = 0;
      for (let k = 0; k < n; k++) sum += from[at + k * inner] as number;
      next[i] = sum;
    }
    from = next;
  }
  return from.length === channels && from !== g ? from : from.slice(0, channels);
}

/**
 * Cross-correlation of `input` `(B, C, H, W)` with `weight` `(O, C / groups, kH, kW)` without
 * dilation, or null when the operands need the general path.
 *
 * @param plan - Windows of one channel group of an image
 */
export function fusedConv(
  input: GradTensor,
  weight: GradTensor,
  bias: GradTensor | undefined,
  plan: WindowPlan,
  groups: number
): GradTensor | null {
  const xT = input.tensor;
  const wT = weight.tensor;
  const dtype = wT.dtype;
  if (dtype !== "float32" && dtype !== "float64") return null;
  for (const t of [xT, wT, bias?.tensor]) {
    if (t && (t.device !== "cpu" || t.dtype !== dtype || t.size === 0)) return null;
  }
  if (!isContiguous(wT.shape, wT.strides)) return null;

  const batch = xT.shape[0] as number;
  const outC = (wT.shape[0] as number) / groups;
  const { channels, height, width, outH, outW } = plan;
  const k = channels * plan.kernel[0] * plan.kernel[1];
  const p = outH * outW;
  const area = height * width;
  const ops = p * k * outC;
  const perGroup = Math.min(batch, Math.ceil(GROUP_OPS / ops));
  /** Calls `run(first, count)` for each group of images. The last one takes the rest. */
  const eachGroup = (run: (first: number, count: number) => void) => {
    const n = Math.floor(batch / perGroup);
    for (let i = 0; i < n; i++) {
      run(i * perGroup, i === n - 1 ? batch - i * perGroup : perGroup);
    }
  };
  const largest = batch - (Math.floor(batch / perGroup) - 1) * perGroup;

  const requiresGrad =
    __isGradEnabled() && (input.requiresGrad || weight.requiresGrad || Boolean(bias?.requiresGrad));
  // The weight gradient reads the windows again, also when the input has changed since.
  const keep = requiresGrad && weight.requiresGrad;
  const like = wT.data as Floats;
  const out = floats(like, batch * groups * outC * p);
  const saved = keep ? floats(like, batch * groups * p * k) : null;
  {
    // Block scope: the backward closure must not hold on to the work arrays.
    const x = read(xT);
    const w = read(wT);
    const cols = saved ?? floats(x, largest * p * k);
    const padded = plan.padding[0] > 0 || plan.padding[1] > 0;
    const b = bias ? read(bias.tensor) : null;
    const y = floats(x, largest * p * outC);
    const strides = { aSM: k, aSK: 1, bSK: 1, bSN: k };
    for (let g = 0; g < groups; g++) {
      eachGroup((first, count) => {
        const at = keep ? (g * batch + first) * p * k : 0;
        if (!keep && padded) cols.fill(0);
        for (let i = 0; i < count; i++) {
          const from = ((first + i) * groups + g) * channels * area;
          gatherWindows(x, from, [area, width, 1], cols, at + i * p * k, plan);
        }
        const rows = count * p;
        const to = y.subarray(0, rows * outC);
        multiplyFloats(cols, [at], w, [g * outC * k], strides, to, rows, k, outC);
        for (let i = 0; i < count; i++) {
          for (let c = 0; c < outC; c++) {
            const o = (((first + i) * groups + g) * outC + c) * p;
            let r = i * p * outC + c;
            if (b === null) {
              for (let j = 0; j < p; j++, r += outC) out[o + j] = y[r] as number;
            } else {
              const add = b[g * outC + c] as number;
              for (let j = 0; j < p; j++, r += outC) out[o + j] = (y[r] as number) + add;
            }
          }
        }
      });
    }
  }

  const wrap = (data: Floats, shape: readonly number[]) =>
    Tensor.fromTypedArray({ data, shape, dtype, device: "cpu" });

  const result: GradTensor = GradTensor.create({
    tensor: wrap(out, [batch, groups * outC, outH, outW]),
    requiresGrad,
    prev: requiresGrad ? [input, weight, ...(bias ? [bias] : [])] : [],
    backward: () => {
      const seed = __readGrad(result);
      if (!requiresGrad || seed === null) return;
      const go = read(seed);
      const w = read(wT);
      const gx = input.requiresGrad ? floats(go, xT.size) : null;
      const gw = weight.requiresGrad ? floats(go, wT.size) : null;
      const rowsOut = floats(go, largest * p * outC);
      const windows = gx ? floats(go, largest * p * k) : null;
      const each = gw ? floats(go, largest * k * outC) : null;
      const total = gw ? new Float64Array(k * outC) : null;
      for (let g = 0; g < groups; g++) {
        total?.fill(0);
        eachGroup((first, count) => {
          for (let i = 0; i < count; i++) {
            for (let c = 0; c < outC; c++) {
              const from = (((first + i) * groups + g) * outC + c) * p;
              let r = i * p * outC + c;
              for (let j = 0; j < p; j++, r += outC) rowsOut[r] = go[from + j] as number;
            }
          }
          if (gx && windows) {
            const strides = { aSM: outC, aSK: 1, bSK: k, bSN: 1 };
            const rows = count * p;
            const to = windows.subarray(0, rows * k);
            multiplyFloats(rowsOut, [0], w, [g * outC * k], strides, to, rows, outC, k);
            for (let i = 0; i < count; i++) {
              const at = ((first + i) * groups + g) * channels * area;
              scatterWindows(windows, i * p * k, k, 1, gx, at, plan);
            }
          }
          if (saved && each && total) {
            const strides = { aSM: 1, aSK: k, bSK: outC, bSN: 1 };
            const size = k * outC;
            const a = Array.from({ length: count }, (_, i) => (g * batch + first + i) * p * k);
            const b = a.map((_, i) => i * p * outC);
            multiplyFloats(
              saved,
              a,
              rowsOut,
              b,
              strides,
              each.subarray(0, count * size),
              k,
              p,
              outC
            );
            for (let at = 0; at < count * size; at += size) {
              for (let i = 0; i < size; i++) {
                total[i] = (total[i] as number) + (each[at + i] as number);
              }
            }
          }
        });
        if (gw && each && total) {
          // A sum of several values never is -0, a single one can be.
          const sums = batch * groups > 1 ? total : each;
          for (let c = 0; c < outC; c++) {
            const row = (g * outC + c) * k;
            for (let i = 0; i < k; i++) gw[row + i] = sums[i * outC + c] as number;
          }
        }
      }
      if (gx) __accumulateNew(input, wrap(gx, xT.shape));
      if (gw) __accumulateNew(weight, wrap(gw, wT.shape));
      if (bias?.requiresGrad) {
        const sums = channelSums(go, batch, groups * outC, outH, outW);
        __accumulateNew(bias, wrap(sums, bias.shape));
      }
    },
  });
  return result;
}
