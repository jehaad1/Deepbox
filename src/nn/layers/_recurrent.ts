/**
 * Fused float32 kernels of the recurrent layers.
 *
 * One graph node covers a whole sequence of one layer and direction, instead of about twenty
 * nodes per time step. The kernels do the same operations in the same order, and round after
 * each of them, so results and gradients equal those of the composed cells bit for bit. That is
 * why every step has its own weight gradient product.
 *
 * @see {@link https://deepbox.dev/docs/nn-recurrent | Deepbox documentation}
 */

import { simdUnaryF32 } from "../../core/backend/cpu_simd";
import { GradTensor, Tensor } from "../../ndarray";
import { __accumulateCopy, __accumulateNew, __isGradEnabled } from "../../ndarray/autograd/index";
import { MIN_OPS, multiplyFloats } from "../../ndarray/linalg/index";
import { readNumbers } from "../../ndarray/ops/_internal";
import { sigmoidScalar } from "../../ndarray/ops/activation";
import { isContiguous } from "../../ndarray/tensor/strides";

const { fround } = Math;

export type CellKind = "tanh" | "relu" | "lstm" | "gru";

export type RecurrentParams = {
  readonly wIh: GradTensor;
  readonly wHh: GradTensor;
  readonly bIh?: GradTensor | undefined;
  readonly bHh?: GradTensor | undefined;
};

/** Sizes of one run and the activations that its backward pass reads, all in time order. */
type Run = {
  readonly steps: number;
  /** Elements of one state: batch times hidden size. */
  readonly size: number;
  readonly batch: number;
  readonly hidden: number;
  readonly gates: number;
  /** Hidden states: the initial one, then the state after each step in the order of the steps. */
  readonly h: Float32Array;
  /** Cell states of an LSTM, laid out like `h`. */
  readonly c: Float32Array;
  /** Sigmoid gates of each step: `[i | f | o]` for an LSTM, `[r | z]` for a GRU. */
  readonly sig: Float32Array;
  /** Tanh values of each step: the candidate, then for an LSTM `tanh(c)`. */
  readonly tan: Float32Array;
  /** Hidden projection of the candidate of a GRU. */
  readonly proj: Float32Array;
};

/** Apply a function in place, with the kernel choice of the tensor operations. */
function activate(op: "tanh" | "sigmoid", values: Float32Array, size: number): void {
  if (size >= 128 && simdUnaryF32(op, values, values)) return;
  if (op === "tanh") {
    for (let i = 0; i < values.length; i++) values[i] = Math.tanh(values[i] as number);
  } else {
    for (let i = 0; i < values.length; i++) values[i] = sigmoidScalar(values[i] as number);
  }
}

/** Rows times a transposed weight plus a bias, for `units` groups of `m` rows. */
function project(
  rows: Float32Array,
  w: Float32Array,
  b: Float32Array | null,
  out: Float32Array,
  units: number,
  m: number,
  k: number,
  n: number
): void {
  const strides = { aSM: k, aSK: 1, bSK: 1, bSN: k };
  // The kernel depends on the size of one step, so that all steps together round like one.
  const each = m * k * n < MIN_OPS.float32 ? m : m * units;
  for (let row = 0; row < m * units; row += each) {
    const to = out.subarray(row * n, (row + each) * n);
    multiplyFloats(rows, [row * k], w, [0], strides, to, each, k, n);
  }
  if (b === null) return;
  for (let at = 0; at < m * units * n; at += n) {
    for (let j = 0; j < n; j++) out[at + j] = (out[at + j] as number) + (b[j] as number);
  }
}

/** Rows of gradients times a weight, for `units` groups of `m` rows. */
function projectBack(
  grads: Float32Array,
  from: number,
  w: Float32Array,
  out: Float32Array,
  units: number,
  m: number,
  k: number,
  n: number
): void {
  const strides = { aSM: k, aSK: 1, bSK: n, bSN: 1 };
  const each = m * k * n < MIN_OPS.float32 ? m : m * units;
  for (let row = 0; row < m * units; row += each) {
    const to = out.subarray(row * n, (row + each) * n);
    multiplyFloats(grads, [from + row * k], w, [0], strides, to, each, k, n);
  }
}

/** The values of a dense host float32 tensor, or null for any other tensor. */
function dense32(t: Tensor): Float32Array | null {
  const data = t.device !== "cpu" || t.dtype !== "float32" ? null : t.data;
  if (!(data instanceof Float32Array) || !isContiguous(t.shape, t.strides)) return null;
  return data.subarray(t.offset, t.offset + t.size);
}

function forwardStep(kind: CellKind, r: Run, s: number, pre: Float32Array, hid: Float32Array) {
  const { size, batch, hidden: H, gates: G, h, c, sig, tan, proj } = r;
  const prev = s * size;
  const next = prev + size;
  if (kind === "tanh" || kind === "relu") {
    if (kind === "tanh") {
      for (let i = 0; i < size; i++) h[next + i] = (pre[i] as number) + (hid[i] as number);
      activate("tanh", h.subarray(next, next + size), size);
      return;
    }
    for (let i = 0; i < size; i++) {
      const v = fround((pre[i] as number) + (hid[i] as number));
      h[next + i] = v <= 0 ? 0 : v;
    }
    return;
  }
  if (kind === "lstm") {
    const at = 3 * prev;
    const gAt = 2 * prev;
    for (let row = 0; row < batch; row++) {
      const from = row * G;
      const to = row * H;
      for (let j = 0; j < H; j++) {
        const k = from + j;
        sig[at + to + j] = (pre[k] as number) + (hid[k] as number);
        sig[at + size + to + j] = (pre[k + H] as number) + (hid[k + H] as number);
        tan[gAt + to + j] = (pre[k + 2 * H] as number) + (hid[k + 2 * H] as number);
        sig[at + 2 * size + to + j] = (pre[k + 3 * H] as number) + (hid[k + 3 * H] as number);
      }
    }
    activate("sigmoid", sig.subarray(at, at + 3 * size), size);
    activate("tanh", tan.subarray(gAt, gAt + size), size);
    for (let i = 0; i < size; i++) {
      const kept = fround((sig[at + size + i] as number) * (c[prev + i] as number));
      const v = kept + fround((sig[at + i] as number) * (tan[gAt + i] as number));
      c[next + i] = v;
      tan[gAt + size + i] = v;
    }
    activate("tanh", tan.subarray(gAt + size, gAt + 2 * size), size);
    for (let i = 0; i < size; i++) {
      h[next + i] = (sig[at + 2 * size + i] as number) * (tan[gAt + size + i] as number);
    }
    return;
  }
  const at = 2 * prev;
  for (let row = 0; row < batch; row++) {
    const from = row * G;
    const to = row * H;
    for (let j = 0; j < H; j++) {
      const k = from + j;
      sig[at + to + j] = (pre[k] as number) + (hid[k] as number);
      sig[at + size + to + j] = (pre[k + H] as number) + (hid[k + H] as number);
      proj[prev + to + j] = hid[k + 2 * H] as number;
    }
  }
  activate("sigmoid", sig.subarray(at, at + 2 * size), size);
  for (let row = 0; row < batch; row++) {
    const from = row * G + 2 * H;
    const to = row * H;
    for (let j = 0; j < H; j++) {
      const i = to + j;
      tan[prev + i] =
        (pre[from + j] as number) + fround((sig[at + i] as number) * (proj[prev + i] as number));
    }
  }
  activate("tanh", tan.subarray(prev, next), size);
  for (let i = 0; i < size; i++) {
    const z = sig[at + size + i] as number;
    h[next + i] =
      fround(fround(1 - z) * (tan[prev + i] as number)) + fround(z * (h[prev + i] as number));
  }
}

/**
 * Backward pass of one step. `dh` and `dc` hold the gradients of its results and receive the
 * direct part of the gradients of the previous state; `gi` and `gh` receive the gradients of the
 * input and hidden projections, which are the same array for all kinds but the GRU.
 */
function backwardStep(
  kind: CellKind,
  r: Run,
  s: number,
  dh: Float32Array,
  dc: Float32Array,
  gi: Float32Array,
  gh: Float32Array
): void {
  const { size, batch, hidden: H, gates: G, h, c, sig, tan, proj } = r;
  const prev = s * size;
  const next = prev + size;
  if (kind === "tanh") {
    for (let i = 0; i < size; i++) {
      const v = h[next + i] as number;
      gi[i] = (dh[i] as number) * fround(1 - fround(v * v));
    }
    return;
  }
  if (kind === "relu") {
    for (let i = 0; i < size; i++) gi[i] = (dh[i] as number) * +((h[next + i] as number) > 0);
    return;
  }
  if (kind === "lstm") {
    const at = 3 * prev;
    const gAt = 2 * prev;
    for (let row = 0; row < batch; row++) {
      const to = row * G;
      for (let j = 0; j < H; j++) {
        const e = row * H + j;
        const i = sig[at + e] as number;
        const f = sig[at + size + e] as number;
        const o = sig[at + 2 * size + e] as number;
        const g = tan[gAt + e] as number;
        const tc = tan[gAt + size + e] as number;
        const d = dh[e] as number;
        const inner = fround(fround(d * o) * fround(1 - fround(tc * tc)));
        const dCell = fround((dc[e] as number) + inner);
        const k = to + j;
        gi[k] = fround(dCell * g) * fround(i * fround(1 - i));
        gi[k + H] = fround(dCell * (c[prev + e] as number)) * fround(f * fround(1 - f));
        gi[k + 2 * H] = fround(dCell * i) * fround(1 - fround(g * g));
        gi[k + 3 * H] = fround(d * tc) * fround(o * fround(1 - o));
        dc[e] = dCell * f;
      }
    }
    return;
  }
  const at = 2 * prev;
  for (let row = 0; row < batch; row++) {
    const to = row * G;
    for (let j = 0; j < H; j++) {
      const e = row * H + j;
      const reset = sig[at + e] as number;
      const z = sig[at + size + e] as number;
      const n = tan[prev + e] as number;
      const d = dh[e] as number;
      const rest = fround(1 - z);
      const dz = fround(fround(d * (h[prev + e] as number)) - fround(d * n));
      const dn = fround(fround(d * rest) * fround(1 - fround(n * n)));
      const k = to + j;
      const gz = fround(dz * fround(z * rest));
      const gr = fround(
        fround(dn * (proj[prev + e] as number)) * fround(reset * fround(1 - reset))
      );
      gi[k] = gr;
      gh[k] = gr;
      gi[k + H] = gz;
      gh[k + H] = gz;
      gi[k + 2 * H] = dn;
      gh[k + 2 * H] = dn * reset;
      dh[e] = d * z;
    }
  }
}

/** Sum of `rows` rows of `values`, in float64 and rounded once. */
function sumRows(values: Float32Array, rows: number, out: Float32Array, acc: Float64Array): void {
  const n = out.length;
  acc.fill(0);
  for (let at = 0; at < rows * n; at += n) {
    for (let j = 0; j < n; j++) acc[j] = (acc[j] as number) + (values[at + j] as number);
  }
  out.set(acc);
}

/**
 * Run one layer in one direction over a `[batch, steps, features]` input.
 *
 * @returns The hidden states `[steps, batch, hidden]` in time order. With `cellState` one more
 *   entry follows, the final cell state. Null when the composed cells have to do the work:
 *   other dtypes, strided weights and sizes of 1.
 */
export function fusedRecurrent(
  kind: CellKind,
  x: GradTensor,
  h0: GradTensor,
  c0: GradTensor | null,
  p: RecurrentParams,
  reverse: boolean,
  cellState: boolean
): GradTensor | null {
  const wIh = dense32(p.wIh.tensor);
  const wHh = dense32(p.wHh.tensor);
  const bIh = p.bIh === undefined ? null : dense32(p.bIh.tensor);
  const bHh = p.bHh === undefined ? null : dense32(p.bHh.tensor);
  const [batch = 0, steps = 0, features = 0] = x.shape;
  const G = p.wIh.shape[0] ?? 0;
  const H = p.wHh.shape[1] ?? 0;
  if (wIh === null || wHh === null || features < 2 || H < 2 || batch < 1) return null;
  if ((p.bIh !== undefined && bIh === null) || (p.bHh !== undefined && bHh === null)) return null;
  for (const t of c0 === null ? [x, h0] : [x, h0, c0]) {
    if (t.tensor.device !== "cpu" || t.dtype !== "float32") return null;
  }

  const size = batch * H;
  // A private copy with the rows of one step next to each other.
  const byStep = readNumbers(x.tensor.transpose([1, 0, 2]), "recurrent");
  if (!(byStep instanceof Float32Array)) return null;
  const source = x.tensor.data;
  const shared = source instanceof Float32Array && source.buffer === byStep.buffer;
  const xs = shared ? byStep.slice() : byStep;

  const parents = [x, h0, c0, p.wIh, p.wHh, p.bIh, p.bHh].filter(
    (node): node is GradTensor => node?.requiresGrad === true
  );
  const requiresGrad = __isGradEnabled() && parents.length > 0;
  const lstm = kind === "lstm";
  const gru = kind === "gru";
  const run: Run = {
    steps,
    size,
    batch,
    hidden: H,
    gates: G,
    h: new Float32Array((steps + 1) * size),
    c: new Float32Array(lstm ? (steps + 1) * size : 0),
    sig: new Float32Array(lstm ? 3 * steps * size : gru ? 2 * steps * size : 0),
    tan: new Float32Array(lstm ? 2 * steps * size : gru ? steps * size : 0),
    proj: new Float32Array(gru ? steps * size : 0),
  };
  run.h.set(readNumbers(h0.tensor, "recurrent") as Float32Array);
  if (c0 !== null) run.c.set(readNumbers(c0.tensor, "recurrent") as Float32Array);

  const rows = batch * G;
  const pre = new Float32Array(steps * rows);
  const hid = new Float32Array(rows);
  project(xs, wIh, bIh, pre, steps, batch, features, G);
  const out = new Float32Array((steps + (cellState ? 1 : 0)) * size);
  for (let s = 0; s < steps; s++) {
    const t = reverse ? steps - 1 - s : s;
    project(run.h.subarray(s * size, (s + 1) * size), wHh, bHh, hid, 1, batch, H, G);
    forwardStep(kind, run, s, pre.subarray(t * rows, (t + 1) * rows), hid);
    out.set(run.h.subarray((s + 1) * size, (s + 2) * size), t * size);
  }
  if (cellState) out.set(run.c.subarray(steps * size), steps * size);

  const wrap = (data: Float32Array, shape: readonly number[]): Tensor =>
    Tensor.fromTypedArray({ data, shape: [...shape], dtype: "float32", device: "cpu" });

  const backward = (): void => {
    const upstream = node.grad;
    if (!requiresGrad || upstream === null) return;
    const go = readNumbers(upstream, "recurrent") as Float32Array;
    const weightIh = dense32(p.wIh.tensor) as Float32Array;
    const weightHh = dense32(p.wHh.tensor) as Float32Array;
    const dh = new Float32Array(size);
    const dc = cellState ? go.slice(steps * size) : new Float32Array(lstm ? size : 0);
    const back = new Float32Array(size);
    const gi = new Float32Array(steps * rows);
    const gh = gru ? new Float32Array(rows) : null;
    // One array serves all steps, because the parameters copy or add it.
    const stepIh = wrap(new Float32Array(G * features), [G, features]);
    const stepHh = wrap(new Float32Array(G * H), [G, H]);
    const stepB = wrap(new Float32Array(G), [G]);
    const acc = new Float64Array(G);
    const byGate = { aSM: 1, aSK: G, bSK: 0, bSN: 1 };
    for (let s = steps - 1; s >= 0; s--) {
      const t = reverse ? steps - 1 - s : s;
      const last = s === steps - 1;
      for (let i = 0; i < size; i++) {
        // In the order of the composed graph: the output, the direct path, the projection.
        const direct = fround((go[t * size + i] as number) + (gru ? (dh[i] as number) : 0));
        dh[i] = last ? direct : direct + (back[i] as number);
      }
      const inputGrad = gi.subarray(t * rows, (t + 1) * rows);
      const hiddenGrad = gh ?? inputGrad;
      backwardStep(kind, run, s, dh, dc, inputGrad, hiddenGrad);
      if (p.wHh.requiresGrad) {
        const strides = { ...byGate, bSK: H };
        const to = stepHh.data as Float32Array;
        multiplyFloats(hiddenGrad, [0], run.h, [s * size], strides, to, G, batch, H);
        __accumulateCopy(p.wHh, stepHh);
      }
      if (p.bHh?.requiresGrad) {
        sumRows(hiddenGrad, batch, stepB.data as Float32Array, acc);
        __accumulateCopy(p.bHh, stepB);
      }
      if (s > 0 || h0.requiresGrad) {
        projectBack(hiddenGrad, 0, weightHh, back, 1, batch, G, H);
      }
    }
    // The composed graph reaches the input projections from the last step to the first in the
    // forward direction, and also in time order in the backward direction.
    for (let t = steps - 1; t >= 0; t--) {
      const inputGrad = gi.subarray(t * rows, (t + 1) * rows);
      if (p.wIh.requiresGrad) {
        const strides = { ...byGate, bSK: features };
        const to = stepIh.data as Float32Array;
        multiplyFloats(inputGrad, [0], xs, [t * batch * features], strides, to, G, batch, features);
        __accumulateCopy(p.wIh, stepIh);
      }
      if (p.bIh?.requiresGrad) {
        sumRows(inputGrad, batch, stepB.data as Float32Array, acc);
        __accumulateCopy(p.bIh, stepB);
      }
    }
    if (h0.requiresGrad) {
      if (gru) for (let i = 0; i < size; i++) back[i] = (dh[i] as number) + (back[i] as number);
      __accumulateNew(h0, wrap(back, h0.shape));
    }
    if (c0?.requiresGrad) __accumulateNew(c0, wrap(dc, c0.shape));
    if (x.requiresGrad) {
      const dx = new Float32Array(steps * batch * features);
      projectBack(gi, 0, weightIh, dx, steps, batch, G, features);
      __accumulateNew(x, wrap(dx, [steps, batch, features]).transpose([1, 0, 2]));
    }
  };
  const node: GradTensor = GradTensor.create({
    tensor: wrap(out, [out.length / size, batch, H]),
    requiresGrad,
    prev: requiresGrad ? parents : [],
    backward,
  });
  return node;
}
