/**
 * Internal synchronous WebAssembly SIMD CPU accelerator.
 *
 * Lazily compiles and instantiates the precompiled SIMD module on first use
 * (zero import-time side effects) and exposes register-blocked GEMM, dense
 * linear algebra factorizations, vectorized element-wise arithmetic/math/
 * transcendental kernels, float classification, and reductions.
 *
 * Every function returns `false` or `null` when WebAssembly SIMD is
 * unavailable, an operation exceeds the 1 GiB scratch memory cap, or a product
 * or factorization overflows, so
 * callers fall back transparently to pure TypeScript with identical semantics.
 *
 * @module core/backend
 * @internal
 * @see {@link https://deepbox.dev/docs/core-config | Core configuration & execution}
 */

import { CPU_SIMD_WASM_BASE64 } from "./cpu_simd_wasm.generated";

const PAGE_BYTES = 65536;
const MAX_PAGES = 16384; // 1 GiB cap so every byte pointer stays in positive i32 range
const MAX_MEMORY_BYTES = MAX_PAGES * PAGE_BYTES;

// log10(2) split so that the float32 product of any float32 exponent with the first part is exact.
const LOG10_2_HI = 0.301025390625;
const LOG10_2_LO = 4.6050389811980175e-6;

type GemmFn = (a: number, b: number, c: number, m: number, k: number, n: number) => void;
type BinFn = (a: number, b: number, out: number, n: number) => void;
type UnFn = (a: number, out: number, n: number) => void;
type RedFn = (a: number, n: number) => number;

interface SimdExports {
  memory: WebAssembly.Memory;
  gemm_f32_nn: GemmFn;
  gemm_f32_nt: GemmFn;
  gemm_f32_tn: GemmFn;
  gemm_f64_nn: GemmFn;
  gemm_f64_nt: GemmFn;
  gemm_f64_tn: GemmFn;
  lu_factor_f64: (a: number, piv: number, n: number) => number;
  lu_solve_f64: (lu: number, piv: number, b: number, x: number, n: number, nrhs: number) => void;
  cholesky_f64: (a: number, l: number, n: number) => number;
  add_f32: BinFn;
  sub_f32: BinFn;
  mul_f32: BinFn;
  div_f32: BinFn;
  max_f32_bin: BinFn;
  min_f32_bin: BinFn;
  add_f64: BinFn;
  sub_f64: BinFn;
  mul_f64: BinFn;
  div_f64: BinFn;
  max_f64: BinFn;
  min_f64: BinFn;
  round_f32: UnFn;
  floor_f32: UnFn;
  ceil_f32: UnFn;
  trunc_f32: UnFn;
  sqrt_f32: UnFn;
  abs_f32: UnFn;
  neg_f32: UnFn;
  round_f64: UnFn;
  floor_f64: UnFn;
  ceil_f64: UnFn;
  trunc_f64: UnFn;
  sqrt_f64: UnFn;
  abs_f64: UnFn;
  neg_f64: UnFn;
  square_f32: UnFn;
  recip_f32: UnFn;
  rsqrt_f32: UnFn;
  relu_f32: UnFn;
  clip_f32: (a: number, out: number, n: number, lo: number, hi: number) => void;
  exp_f32: UnFn;
  sigmoid_f32: UnFn;
  tanh_f32: UnFn;
  log_f32: (a: number, out: number, n: number, hi: number, lo: number, scale: number) => void;
  sincos_f32: (a: number, out: number, n: number, isCos: number) => number;
  classify_f32: (a: number, out: number, n: number, mode: number) => void;
  sum_f32: RedFn;
  sum_f64: RedFn;
  euclidean_f64: (
    a: number,
    b: number,
    out: number,
    n: number,
    k: number,
    m: number,
    symmetric: number
  ) => void;
  product_to_euclidean_f64: (
    c: number,
    xNorms: number,
    yNorms: number,
    n: number,
    m: number
  ) => number;
  all_finite_f32: RedFn;
  all_finite_f64: RedFn;
  max_f32: RedFn;
  min_f32: RedFn;
  sumsq_centered_f32: (a: number, n: number, mean: number) => number;
  sumsq_f64: RedFn;
  expm1_f32: UnFn;
  log1p_f32: UnFn;
  sinh_f32: UnFn;
  cosh_f32: UnFn;
  arange_f32: (out: number, start: number, step: number, n: number) => void;
  cmp_f32: (a: number, b: number, out: number, n: number, mode: number) => void;
}

interface SimdState {
  exports: SimdExports;
  memory: WebAssembly.Memory;
  buffer: ArrayBuffer;
  f32: Float32Array;
  f64: Float64Array;
  i32: Int32Array;
  u8: Uint8Array;
}

export type SimdBinaryOp = "add" | "sub" | "mul" | "div" | "max" | "min";

export type SimdUnaryF32Op =
  | "round"
  | "floor"
  | "ceil"
  | "trunc"
  | "sqrt"
  | "abs"
  | "neg"
  | "square"
  | "recip"
  | "rsqrt"
  | "relu"
  | "exp"
  | "sigmoid"
  | "tanh"
  | "log"
  | "expm1"
  | "log1p"
  | "log2"
  | "log10"
  | "sinh"
  | "cosh";

export type SimdUnaryF64Op = "round" | "floor" | "ceil" | "trunc" | "sqrt" | "abs" | "neg";

let state: SimdState | null = null;
let initAttempted = false;

function decodeBase64(b64: string): Uint8Array<ArrayBuffer> {
  if (typeof Buffer !== "undefined") {
    const buf = Buffer.from(b64, "base64");
    const out = new Uint8Array(new ArrayBuffer(buf.byteLength));
    out.set(buf);
    return out;
  }
  const binary = atob(b64);
  const out = new Uint8Array(new ArrayBuffer(binary.length));
  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

function buildState(instance: WebAssembly.Instance): SimdState {
  const raw = instance.exports as Record<string, unknown>;
  const memory = raw["memory"] as WebAssembly.Memory;
  const buffer = memory.buffer;
  const exports: SimdExports = {
    memory,
    gemm_f32_nn: raw["gemm_f32_nn"] as GemmFn,
    gemm_f32_nt: raw["gemm_f32_nt"] as GemmFn,
    gemm_f32_tn: raw["gemm_f32_tn"] as GemmFn,
    gemm_f64_nn: raw["gemm_f64_nn"] as GemmFn,
    gemm_f64_nt: raw["gemm_f64_nt"] as GemmFn,
    gemm_f64_tn: raw["gemm_f64_tn"] as GemmFn,
    lu_factor_f64: raw["lu_factor_f64"] as SimdExports["lu_factor_f64"],
    lu_solve_f64: raw["lu_solve_f64"] as SimdExports["lu_solve_f64"],
    cholesky_f64: raw["cholesky_f64"] as SimdExports["cholesky_f64"],
    add_f32: raw["add_f32"] as BinFn,
    sub_f32: raw["sub_f32"] as BinFn,
    mul_f32: raw["mul_f32"] as BinFn,
    div_f32: raw["div_f32"] as BinFn,
    max_f32_bin: raw["max_f32_bin"] as BinFn,
    min_f32_bin: raw["min_f32_bin"] as BinFn,
    add_f64: raw["add_f64"] as BinFn,
    sub_f64: raw["sub_f64"] as BinFn,
    mul_f64: raw["mul_f64"] as BinFn,
    div_f64: raw["div_f64"] as BinFn,
    max_f64: raw["max_f64"] as BinFn,
    min_f64: raw["min_f64"] as BinFn,
    round_f32: raw["round_f32"] as UnFn,
    floor_f32: raw["floor_f32"] as UnFn,
    ceil_f32: raw["ceil_f32"] as UnFn,
    trunc_f32: raw["trunc_f32"] as UnFn,
    sqrt_f32: raw["sqrt_f32"] as UnFn,
    abs_f32: raw["abs_f32"] as UnFn,
    neg_f32: raw["neg_f32"] as UnFn,
    round_f64: raw["round_f64"] as UnFn,
    floor_f64: raw["floor_f64"] as UnFn,
    ceil_f64: raw["ceil_f64"] as UnFn,
    trunc_f64: raw["trunc_f64"] as UnFn,
    sqrt_f64: raw["sqrt_f64"] as UnFn,
    abs_f64: raw["abs_f64"] as UnFn,
    neg_f64: raw["neg_f64"] as UnFn,
    square_f32: raw["square_f32"] as UnFn,
    recip_f32: raw["recip_f32"] as UnFn,
    rsqrt_f32: raw["rsqrt_f32"] as UnFn,
    relu_f32: raw["relu_f32"] as UnFn,
    clip_f32: raw["clip_f32"] as SimdExports["clip_f32"],
    exp_f32: raw["exp_f32"] as UnFn,
    sigmoid_f32: raw["sigmoid_f32"] as UnFn,
    tanh_f32: raw["tanh_f32"] as UnFn,
    log_f32: raw["log_f32"] as SimdExports["log_f32"],
    sincos_f32: raw["sincos_f32"] as SimdExports["sincos_f32"],
    classify_f32: raw["classify_f32"] as SimdExports["classify_f32"],
    sum_f32: raw["sum_f32"] as RedFn,
    sum_f64: raw["sum_f64"] as RedFn,
    euclidean_f64: raw["euclidean_f64"] as SimdExports["euclidean_f64"],
    product_to_euclidean_f64: raw[
      "product_to_euclidean_f64"
    ] as SimdExports["product_to_euclidean_f64"],
    all_finite_f32: raw["all_finite_f32"] as RedFn,
    all_finite_f64: raw["all_finite_f64"] as RedFn,
    max_f32: raw["max_f32"] as RedFn,
    min_f32: raw["min_f32"] as RedFn,
    sumsq_centered_f32: raw["sumsq_centered_f32"] as SimdExports["sumsq_centered_f32"],
    sumsq_f64: raw["sumsq_f64"] as RedFn,
    expm1_f32: raw["expm1_f32"] as UnFn,
    log1p_f32: raw["log1p_f32"] as UnFn,
    sinh_f32: raw["sinh_f32"] as UnFn,
    cosh_f32: raw["cosh_f32"] as UnFn,
    arange_f32: raw["arange_f32"] as SimdExports["arange_f32"],
    cmp_f32: raw["cmp_f32"] as SimdExports["cmp_f32"],
  };
  return {
    exports,
    memory,
    buffer,
    f32: new Float32Array(buffer),
    f64: new Float64Array(buffer),
    i32: new Int32Array(buffer),
    u8: new Uint8Array(buffer),
  };
}

function getState(): SimdState | null {
  if (state !== null) return state;
  if (initAttempted) return null;
  initAttempted = true;
  if (typeof WebAssembly === "undefined" || typeof WebAssembly.Module !== "function") {
    return null;
  }
  try {
    const bytes = decodeBase64(CPU_SIMD_WASM_BASE64);
    const mod = new WebAssembly.Module(bytes);
    const inst = new WebAssembly.Instance(mod);
    state = buildState(inst);
    return state;
  } catch {
    // Sync compile can be rejected on older browser main threads; try async warmup for future calls.
    try {
      const bytes = decodeBase64(CPU_SIMD_WASM_BASE64);
      void WebAssembly.instantiate(bytes).then(
        (res) => {
          if (state === null) {
            const inst =
              typeof res === "object" && res !== null && "instance" in res
                ? (res as { instance: WebAssembly.Instance }).instance
                : (res as WebAssembly.Instance);
            state = buildState(inst);
          }
        },
        () => undefined
      );
    } catch {
      // WASM SIMD unsupported in this runtime; permanently use JS fallback.
    }
    return null;
  }
}

/**
 * Round a byte count up to a multiple of 16. Sizes are computed with ordinary number
 * arithmetic, not 32-bit shifts, so requests of 2 GiB and more stay positive and reach the
 * cap check in {@link ensureBytes}.
 */
function align16(bytes: number): number {
  return Math.ceil(bytes / 16) * 16;
}

function ensureBytes(s: SimdState, bytes: number): boolean {
  if (bytes <= s.buffer.byteLength) return true;
  if (bytes > MAX_MEMORY_BYTES) return false;
  const neededPages = Math.ceil((bytes - s.buffer.byteLength) / PAGE_BYTES);
  try {
    s.memory.grow(neededPages);
  } catch {
    return false;
  }
  const buf = s.memory.buffer;
  s.buffer = buf;
  s.f32 = new Float32Array(buf);
  s.f64 = new Float64Array(buf);
  s.i32 = new Int32Array(buf);
  s.u8 = new Uint8Array(buf);
  return true;
}

/** Check whether the internal CPU WASM SIMD accelerator is available. */
export function isCpuSimdAvailable(): boolean {
  return getState() !== null;
}

/**
 * Run `fn` with the accelerator switched off, so every kernel reports "unavailable" and
 * callers take their TypeScript path. For tests only: no entry point exports it, so the
 * bundler drops it from the published package. `fn` must be synchronous, because the
 * accelerator is restored as soon as it returns or throws.
 *
 * It clears the cached instance that {@link getState} already checks, so kernels need no
 * extra test on their hot path.
 */
export function withCpuSimdDisabled<T>(fn: () => T): T {
  getState();
  const savedState = state;
  const savedAttempted = initAttempted;
  state = null;
  initAttempted = true;
  try {
    return fn();
  } finally {
    state = savedState;
    initAttempted = savedAttempted;
  }
}

function copyF32In(
  dst: Float32Array,
  dstOff: number,
  src: Float32Array,
  srcOff: number,
  len: number
): void {
  if (srcOff === 0 && src.length === len) {
    dst.set(src, dstOff);
  } else {
    dst.set(src.subarray(srcOff, srcOff + len), dstOff);
  }
}

function copyF64In(
  dst: Float64Array,
  dstOff: number,
  src: Float64Array,
  srcOff: number,
  len: number
): void {
  if (srcOff === 0 && src.length === len) {
    dst.set(src, dstOff);
  } else {
    dst.set(src.subarray(srcOff, srcOff + len), dstOff);
  }
}

/**
 * Whether a product overflowed: the result C holds a NaN or infinity although A and B are finite.
 *
 * The float32 kernels accumulate in float32 and the float64 `NT` kernel adds its terms in lane
 * order, so either can overflow where the TypeScript kernels, which accumulate in float64 in
 * ascending order, stay finite. The callers then return `false` before writing `out`, and the
 * TypeScript path computes the result. The inputs are read only when the result is not finite,
 * and a product with NaN or infinite inputs keeps its SIMD result, because the TypeScript path
 * would be many times slower and could not make it finite.
 */
function productOverflowed(
  allFinite: RedFn,
  aPtr: number,
  aLen: number,
  bPtr: number,
  bLen: number,
  cPtr: number,
  cLen: number
): boolean {
  return allFinite(cPtr, cLen) === 0 && allFinite(aPtr, aLen) !== 0 && allFinite(bPtr, bLen) !== 0;
}

/** Compute C[m,n] = A[m,k] @ B[k,n] in float32 using WASM SIMD. */
export function simdGemmF32NN(
  a: Float32Array,
  aOff: number,
  b: Float32Array,
  bOff: number,
  out: Float32Array,
  oOff: number,
  m: number,
  k: number,
  n: number
): boolean {
  const s = getState();
  if (s === null) return false;
  const aLen = m * k;
  const bLen = k * n;
  const cLen = m * n;
  const aPtr = 0;
  const bPtr = align16(aLen * 4);
  const cPtr = align16(bPtr + bLen * 4);
  const total = cPtr + cLen * 4;
  if (!ensureBytes(s, total)) return false;
  copyF32In(s.f32, aPtr >> 2, a, aOff, aLen);
  copyF32In(s.f32, bPtr >> 2, b, bOff, bLen);
  s.exports.gemm_f32_nn(aPtr, bPtr, cPtr, m, k, n);
  if (productOverflowed(s.exports.all_finite_f32, aPtr, aLen, bPtr, bLen, cPtr, cLen)) return false;
  out.set(s.f32.subarray(cPtr >> 2, (cPtr >> 2) + cLen), oOff);
  return true;
}

/** Compute C[m,n] = A[m,k] @ B[n,k]^T in float32 using WASM SIMD (zero-transpose Linear forward). */
export function simdGemmF32NT(
  a: Float32Array,
  aOff: number,
  b: Float32Array,
  bOff: number,
  out: Float32Array,
  oOff: number,
  m: number,
  k: number,
  n: number
): boolean {
  const s = getState();
  if (s === null) return false;
  const aLen = m * k;
  const bLen = n * k;
  const cLen = m * n;
  const aPtr = 0;
  const bPtr = align16(aLen * 4);
  const cPtr = align16(bPtr + bLen * 4);
  const total = cPtr + cLen * 4;
  if (!ensureBytes(s, total)) return false;
  copyF32In(s.f32, aPtr >> 2, a, aOff, aLen);
  copyF32In(s.f32, bPtr >> 2, b, bOff, bLen);
  s.exports.gemm_f32_nt(aPtr, bPtr, cPtr, m, k, n);
  if (productOverflowed(s.exports.all_finite_f32, aPtr, aLen, bPtr, bLen, cPtr, cLen)) return false;
  out.set(s.f32.subarray(cPtr >> 2, (cPtr >> 2) + cLen), oOff);
  return true;
}

/** Compute C[m,n] = A[k,m]^T @ B[k,n] in float32 using WASM SIMD (zero-transpose Linear backward). */
export function simdGemmF32TN(
  a: Float32Array,
  aOff: number,
  b: Float32Array,
  bOff: number,
  out: Float32Array,
  oOff: number,
  m: number,
  k: number,
  n: number
): boolean {
  const s = getState();
  if (s === null) return false;
  const aLen = k * m;
  const bLen = k * n;
  const cLen = m * n;
  const aPtr = 0;
  const bPtr = align16(aLen * 4);
  const cPtr = align16(bPtr + bLen * 4);
  const total = cPtr + cLen * 4;
  if (!ensureBytes(s, total)) return false;
  copyF32In(s.f32, aPtr >> 2, a, aOff, aLen);
  copyF32In(s.f32, bPtr >> 2, b, bOff, bLen);
  s.exports.gemm_f32_tn(aPtr, bPtr, cPtr, m, k, n);
  if (productOverflowed(s.exports.all_finite_f32, aPtr, aLen, bPtr, bLen, cPtr, cLen)) return false;
  out.set(s.f32.subarray(cPtr >> 2, (cPtr >> 2) + cLen), oOff);
  return true;
}

/** Compute C[m,n] = A[m,k] @ B[k,n] in float64 using WASM SIMD. */
export function simdGemmF64NN(
  a: Float64Array,
  aOff: number,
  b: Float64Array,
  bOff: number,
  out: Float64Array,
  oOff: number,
  m: number,
  k: number,
  n: number
): boolean {
  const s = getState();
  if (s === null) return false;
  const aLen = m * k;
  const bLen = k * n;
  const cLen = m * n;
  const aPtr = 0;
  const bPtr = align16(aLen * 8);
  const cPtr = align16(bPtr + bLen * 8);
  const total = cPtr + cLen * 8;
  if (!ensureBytes(s, total)) return false;
  copyF64In(s.f64, aPtr >> 3, a, aOff, aLen);
  copyF64In(s.f64, bPtr >> 3, b, bOff, bLen);
  s.exports.gemm_f64_nn(aPtr, bPtr, cPtr, m, k, n);
  out.set(s.f64.subarray(cPtr >> 3, (cPtr >> 3) + cLen), oOff);
  return true;
}

/** Compute C[m,n] = A[m,k] @ B[n,k]^T in float64 using WASM SIMD. */
export function simdGemmF64NT(
  a: Float64Array,
  aOff: number,
  b: Float64Array,
  bOff: number,
  out: Float64Array,
  oOff: number,
  m: number,
  k: number,
  n: number
): boolean {
  const s = getState();
  if (s === null) return false;
  const aLen = m * k;
  const bLen = n * k;
  const cLen = m * n;
  const aPtr = 0;
  const bPtr = align16(aLen * 8);
  const cPtr = align16(bPtr + bLen * 8);
  const total = cPtr + cLen * 8;
  if (!ensureBytes(s, total)) return false;
  copyF64In(s.f64, aPtr >> 3, a, aOff, aLen);
  copyF64In(s.f64, bPtr >> 3, b, bOff, bLen);
  s.exports.gemm_f64_nt(aPtr, bPtr, cPtr, m, k, n);
  if (productOverflowed(s.exports.all_finite_f64, aPtr, aLen, bPtr, bLen, cPtr, cLen)) return false;
  out.set(s.f64.subarray(cPtr >> 3, (cPtr >> 3) + cLen), oOff);
  return true;
}

/** Compute C[m,n] = A[k,m]^T @ B[k,n] in float64 using WASM SIMD. */
export function simdGemmF64TN(
  a: Float64Array,
  aOff: number,
  b: Float64Array,
  bOff: number,
  out: Float64Array,
  oOff: number,
  m: number,
  k: number,
  n: number
): boolean {
  const s = getState();
  if (s === null) return false;
  const aLen = k * m;
  const bLen = k * n;
  const cLen = m * n;
  const aPtr = 0;
  const bPtr = align16(aLen * 8);
  const cPtr = align16(bPtr + bLen * 8);
  const total = cPtr + cLen * 8;
  if (!ensureBytes(s, total)) return false;
  copyF64In(s.f64, aPtr >> 3, a, aOff, aLen);
  copyF64In(s.f64, bPtr >> 3, b, bOff, bLen);
  s.exports.gemm_f64_tn(aPtr, bPtr, cPtr, m, k, n);
  out.set(s.f64.subarray(cPtr >> 3, (cPtr >> 3) + cLen), oOff);
  return true;
}

/**
 * Euclidean distances between the rows of A[n,k] and B[m,k] in float64, summed from the
 * differences. When `a` and `b` are the same array the result is symmetric with a zero diagonal.
 * The squares are not scaled, so they must not overflow or underflow.
 */
export function simdEuclideanF64(
  a: Float64Array,
  b: Float64Array,
  out: Float64Array,
  n: number,
  k: number,
  m: number
): boolean {
  const s = getState();
  if (s === null) return false;
  const aLen = n * k;
  const cLen = n * m;
  const symmetric = a === b;
  const bPtr = symmetric ? 0 : align16(aLen * 8);
  const cPtr = align16(bPtr + m * k * 8);
  if (!ensureBytes(s, cPtr + cLen * 8)) return false;
  copyF64In(s.f64, 0, a, 0, aLen);
  if (!symmetric) copyF64In(s.f64, bPtr >> 3, b, 0, m * k);
  s.exports.euclidean_f64(0, bPtr, cPtr, n, k, m, symmetric ? 1 : 0);
  out.set(s.f64.subarray(cPtr >> 3, (cPtr >> 3) + cLen));
  return true;
}

/**
 * Euclidean distances like {@link simdEuclideanF64}, but from the matrix product, which is faster
 * for many columns. Returns the number of distances that this method cannot compute accurately,
 * which are NaN in `out`, or `null` when unavailable or when a row is too large or too small to
 * square (an all-zero row included).
 */
export function simdEuclideanFromProductF64(
  a: Float64Array,
  b: Float64Array,
  out: Float64Array,
  n: number,
  k: number,
  m: number
): number | null {
  const s = getState();
  if (s === null) return null;
  const bPtr = align16(n * k * 8);
  const cPtr = align16(bPtr + m * k * 8);
  const xNorms = align16(cPtr + n * m * 8);
  const yNorms = align16(xNorms + n * 8);
  if (!ensureBytes(s, yNorms + m * 8)) return null;
  copyF64In(s.f64, 0, a, 0, n * k);
  copyF64In(s.f64, bPtr >> 3, b, 0, m * k);
  for (const [rows, count, norms] of [
    [0, n, xNorms],
    [bPtr, m, yNorms],
  ] as const) {
    for (let i = 0; i < count; i++) {
      const norm = s.exports.sumsq_f64(rows + i * k * 8, k);
      if (!(norm < 1e280 && norm > 1e-280)) return null;
      s.f64[(norms >> 3) + i] = norm;
    }
  }
  s.exports.gemm_f64_nt(0, bPtr, cPtr, n, k, m);
  const kept = s.exports.product_to_euclidean_f64(cPtr, xNorms, yNorms, n, m);
  out.set(s.f64.subarray(cPtr >> 3, (cPtr >> 3) + n * m));
  return n * m - kept;
}

/**
 * In-place square LU factorization with partial pivoting in float64.
 * Returns `+1` or `-1` (permutation sign), `0` if singular, or `null` if unavailable.
 */
export function simdLuFactorF64(a: Float64Array, piv: Int32Array, n: number): number | null {
  const s = getState();
  if (s === null) return null;
  const nn = n * n;
  const aPtr = 0;
  const pivPtr = align16(nn * 8);
  const total = pivPtr + n * 4;
  if (!ensureBytes(s, total)) return null;
  s.f64.set(a.subarray(0, nn), 0);
  const sign = s.exports.lu_factor_f64(aPtr, pivPtr, n);
  if (sign !== 0) {
    a.set(s.f64.subarray(0, nn), 0);
    piv.set(s.i32.subarray(pivPtr >> 2, (pivPtr >> 2) + n), 0);
  }
  return sign;
}

/** Solve `LU @ X = P @ B` into `x` (`n x nrhs`) in float64 using WASM SIMD. */
export function simdLuSolveF64(
  lu: Float64Array,
  piv: Int32Array,
  b: Float64Array,
  x: Float64Array,
  n: number,
  nrhs: number
): boolean {
  const s = getState();
  if (s === null) return false;
  const nn = n * n;
  const nb = n * nrhs;
  const luPtr = 0;
  const pivPtr = align16(nn * 8);
  const bPtr = align16(pivPtr + n * 4);
  const xPtr = align16(bPtr + nb * 8);
  const total = xPtr + nb * 8;
  if (!ensureBytes(s, total)) return false;
  s.f64.set(lu.subarray(0, nn), 0);
  s.i32.set(piv.subarray(0, n), pivPtr >> 2);
  s.f64.set(b.subarray(0, nb), bPtr >> 3);
  s.exports.lu_solve_f64(luPtr, pivPtr, bPtr, xPtr, n, nrhs);
  x.set(s.f64.subarray(xPtr >> 3, (xPtr >> 3) + nb), 0);
  return true;
}

/**
 * Combined square LU factorization + solve (`A @ X = B`) in one WASM memory trip!
 * Returns `+1`/`-1` on success, `0` if singular, or `null` if unavailable or if a pivot is not
 * finite, so that the caller's TypeScript path reports the overflow.
 */
export function simdLuFactorSolveF64(
  a: Float64Array,
  b: Float64Array,
  x: Float64Array,
  n: number,
  nrhs: number
): number | null {
  const s = getState();
  if (s === null) return null;
  const nn = n * n;
  const nb = n * nrhs;
  const aPtr = 0;
  const pivPtr = align16(nn * 8);
  const bPtr = align16(pivPtr + n * 4);
  const xPtr = align16(bPtr + nb * 8);
  const total = xPtr + nb * 8;
  if (!ensureBytes(s, total)) return null;
  s.f64.set(a.subarray(0, nn), 0);
  const sign = s.exports.lu_factor_f64(aPtr, pivPtr, n);
  if (sign === 0) return 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(s.f64[i * n + i] as number)) return null;
  }
  s.f64.set(b.subarray(0, nb), bPtr >> 3);
  s.exports.lu_solve_f64(aPtr, pivPtr, bPtr, xPtr, n, nrhs);
  x.set(s.f64.subarray(xPtr >> 3, (xPtr >> 3) + nb), 0);
  return sign;
}

/**
 * Cholesky decomposition `A = L @ L^T` in float64 using WASM SIMD.
 * Returns `-1` on success, the 0-based failing row if not positive definite,
 * or `null` if unavailable.
 */
export function simdCholeskyF64(a: Float64Array, l: Float64Array, n: number): number | null {
  const s = getState();
  if (s === null) return null;
  const nn = n * n;
  const aPtr = 0;
  const lPtr = align16(nn * 8);
  const total = lPtr + nn * 8;
  if (!ensureBytes(s, total)) return null;
  s.f64.set(a.subarray(0, nn), 0);
  const failRow = s.exports.cholesky_f64(aPtr, lPtr, n);
  if (failRow === -1) {
    l.set(s.f64.subarray(lPtr >> 3, (lPtr >> 3) + nn), 0);
  }
  return failRow;
}

/** Element-wise binary float32 kernel (`add`, `sub`, `mul`, `div`, `max`, `min`). */
export function simdBinaryF32(
  op: SimdBinaryOp,
  a: Float32Array,
  b: Float32Array,
  out: Float32Array
): boolean {
  const s = getState();
  if (s === null) return false;
  const n = a.length;
  const aPtr = 0;
  const bPtr = align16(n * 4);
  const total = bPtr + n * 4;
  if (!ensureBytes(s, total)) return false;
  s.f32.set(a, 0);
  s.f32.set(b, bPtr >> 2);
  const ex = s.exports;
  if (op === "add") ex.add_f32(aPtr, bPtr, aPtr, n);
  else if (op === "sub") ex.sub_f32(aPtr, bPtr, aPtr, n);
  else if (op === "mul") ex.mul_f32(aPtr, bPtr, aPtr, n);
  else if (op === "div") ex.div_f32(aPtr, bPtr, aPtr, n);
  else if (op === "max") ex.max_f32_bin(aPtr, bPtr, aPtr, n);
  else ex.min_f32_bin(aPtr, bPtr, aPtr, n);
  out.set(s.f32.subarray(0, n));
  return true;
}

/** Element-wise binary float64 kernel (`add`, `sub`, `mul`, `div`, `max`, `min`). */
export function simdBinaryF64(
  op: SimdBinaryOp,
  a: Float64Array,
  b: Float64Array,
  out: Float64Array
): boolean {
  const s = getState();
  if (s === null) return false;
  const n = a.length;
  const aPtr = 0;
  const bPtr = align16(n * 8);
  const total = bPtr + n * 8;
  if (!ensureBytes(s, total)) return false;
  s.f64.set(a, 0);
  s.f64.set(b, bPtr >> 3);
  const ex = s.exports;
  if (op === "add") ex.add_f64(aPtr, bPtr, aPtr, n);
  else if (op === "sub") ex.sub_f64(aPtr, bPtr, aPtr, n);
  else if (op === "mul") ex.mul_f64(aPtr, bPtr, aPtr, n);
  else if (op === "div") ex.div_f64(aPtr, bPtr, aPtr, n);
  else if (op === "max") ex.max_f64(aPtr, bPtr, aPtr, n);
  else ex.min_f64(aPtr, bPtr, aPtr, n);
  out.set(s.f64.subarray(0, n));
  return true;
}

/** Element-wise unary float32 kernel (runs in-place in scratch memory for cache locality). */
export function simdUnaryF32(op: SimdUnaryF32Op, a: Float32Array, out: Float32Array): boolean {
  const s = getState();
  if (s === null) return false;
  const n = a.length;
  if (!ensureBytes(s, n * 4)) return false;
  s.f32.set(a, 0);
  const ex = s.exports;
  switch (op) {
    case "round":
      ex.round_f32(0, 0, n);
      break;
    case "floor":
      ex.floor_f32(0, 0, n);
      break;
    case "ceil":
      ex.ceil_f32(0, 0, n);
      break;
    case "trunc":
      ex.trunc_f32(0, 0, n);
      break;
    case "sqrt":
      ex.sqrt_f32(0, 0, n);
      break;
    case "abs":
      ex.abs_f32(0, 0, n);
      break;
    case "neg":
      ex.neg_f32(0, 0, n);
      break;
    case "square":
      ex.square_f32(0, 0, n);
      break;
    case "recip":
      ex.recip_f32(0, 0, n);
      break;
    case "rsqrt":
      ex.rsqrt_f32(0, 0, n);
      break;
    case "relu":
      ex.relu_f32(0, 0, n);
      break;
    case "exp":
      ex.exp_f32(0, 0, n);
      break;
    case "sigmoid":
      ex.sigmoid_f32(0, 0, n);
      break;
    case "tanh":
      ex.tanh_f32(0, 0, n);
      break;
    case "log":
      ex.log_f32(0, 0, n, 0.693145751953125, 1.428606765330187e-6, 1);
      break;
    case "expm1":
      ex.expm1_f32(0, 0, n);
      break;
    case "log1p":
      ex.log1p_f32(0, 0, n);
      break;
    case "log2":
      ex.log_f32(0, 0, n, 1, 0, Math.LOG2E);
      break;
    case "log10":
      ex.log_f32(0, 0, n, LOG10_2_HI, LOG10_2_LO, Math.LOG10E);
      break;
    case "sinh":
      ex.sinh_f32(0, 0, n);
      break;
    case "cosh":
      ex.cosh_f32(0, 0, n);
      break;
  }
  out.set(s.f32.subarray(0, n));
  return true;
}

/** Element-wise unary float64 kernel. */
export function simdUnaryF64(op: SimdUnaryF64Op, a: Float64Array, out: Float64Array): boolean {
  const s = getState();
  if (s === null) return false;
  const n = a.length;
  if (!ensureBytes(s, n * 8)) return false;
  s.f64.set(a, 0);
  const ex = s.exports;
  switch (op) {
    case "round":
      ex.round_f64(0, 0, n);
      break;
    case "floor":
      ex.floor_f64(0, 0, n);
      break;
    case "ceil":
      ex.ceil_f64(0, 0, n);
      break;
    case "trunc":
      ex.trunc_f64(0, 0, n);
      break;
    case "sqrt":
      ex.sqrt_f64(0, 0, n);
      break;
    case "abs":
      ex.abs_f64(0, 0, n);
      break;
    case "neg":
      ex.neg_f64(0, 0, n);
      break;
  }
  out.set(s.f64.subarray(0, n));
  return true;
}

/** Element-wise float32 clip: `min(max(a[i], lo), hi)` with NaN propagation. */
export function simdClipF32(a: Float32Array, out: Float32Array, lo: number, hi: number): boolean {
  const s = getState();
  if (s === null) return false;
  const n = a.length;
  if (!ensureBytes(s, n * 4)) return false;
  s.f32.set(a, 0);
  s.exports.clip_f32(0, 0, n, lo, hi);
  out.set(s.f32.subarray(0, n));
  return true;
}

/** Element-wise float32 sin/cos via 3-part Cody-Waite reduction (returns false if any |x| > 8192 or non-finite). */
export function simdSinCosF32(a: Float32Array, out: Float32Array, isCos: boolean): boolean {
  const s = getState();
  if (s === null) return false;
  const n = a.length;
  if (!ensureBytes(s, n * 4)) return false;
  s.f32.set(a, 0);
  const ok = s.exports.sincos_f32(0, 0, n, isCos ? 1 : 0);
  if (ok === 0) return false;
  out.set(s.f32.subarray(0, n));
  return true;
}

/** Float32 classification: mode 0 = isnan, 1 = isinf, 2 = isfinite -> writes 0/1 bytes into `out`. */
export function simdClassifyF32(a: Float32Array, out: Uint8Array, mode: 0 | 1 | 2): boolean {
  const s = getState();
  if (s === null) return false;
  const n = a.length;
  const aPtr = 0;
  const outPtr = align16(n * 4);
  const total = outPtr + n;
  if (!ensureBytes(s, total)) return false;
  s.f32.set(a, 0);
  s.exports.classify_f32(aPtr, outPtr, n, mode);
  out.set(s.u8.subarray(outPtr, outPtr + n));
  return true;
}

/** Exact float64-accumulated sum of float32 array. */
export function simdSumF32(a: Float32Array): number | null {
  const s = getState();
  if (s === null) return null;
  const n = a.length;
  if (n === 0) return 0;
  if (!ensureBytes(s, n * 4)) return null;
  s.f32.set(a, 0);
  return s.exports.sum_f32(0, n);
}

/** Exact float64 sum of float64 array. */
export function simdSumF64(a: Float64Array): number | null {
  const s = getState();
  if (s === null) return null;
  const n = a.length;
  if (n === 0) return 0;
  if (!ensureBytes(s, n * 8)) return null;
  s.f64.set(a, 0);
  return s.exports.sum_f64(0, n);
}

/** Maximum of non-empty float32 array (NaN-propagating). */
export function simdMaxF32(a: Float32Array): number | null {
  const s = getState();
  if (s === null || a.length === 0) return null;
  const n = a.length;
  if (!ensureBytes(s, n * 4)) return null;
  s.f32.set(a, 0);
  return s.exports.max_f32(0, n);
}

/** Minimum of non-empty float32 array (NaN-propagating). */
export function simdMinF32(a: Float32Array): number | null {
  const s = getState();
  if (s === null || a.length === 0) return null;
  const n = a.length;
  if (!ensureBytes(s, n * 4)) return null;
  s.f32.set(a, 0);
  return s.exports.min_f32(0, n);
}

/** Centered sum of squares `sum((a[i] - mean)^2)` in float64 for float32 array. */
export function simdSumSqCenteredF32(a: Float32Array, mean: number): number | null {
  const s = getState();
  if (s === null) return null;
  const n = a.length;
  if (!ensureBytes(s, n * 4)) return null;
  s.f32.set(a, 0);
  return s.exports.sumsq_centered_f32(0, n, mean);
}

/** Sum of squares `sum(a[i]^2)` in float64 for float64 array. */
export function simdSumSqF64(a: Float64Array): number | null {
  const s = getState();
  if (s === null) return null;
  const n = a.length;
  if (!ensureBytes(s, n * 8)) return null;
  s.f64.set(a, 0);
  return s.exports.sumsq_f64(0, n);
}

/** Fill float32 array with `f32(start + i * step)` using exact f64x2 SIMD arithmetic. */
export function simdArangeF32(out: Float32Array, start: number, step: number): boolean {
  const s = getState();
  if (s === null) return false;
  const n = out.length;
  if (!ensureBytes(s, n * 4)) return false;
  s.exports.arange_f32(0, start, step, n);
  out.set(s.f32.subarray(0, n));
  return true;
}

/** Element-wise float32 comparison (`eq`, `neq`, `gt`, `ge`, `lt`, `le`) into `Uint8Array`. */
export function simdCompareF32(
  op: "eq" | "neq" | "gt" | "ge" | "lt" | "le",
  a: Float32Array,
  b: Float32Array,
  out: Uint8Array
): boolean {
  const s = getState();
  if (s === null) return false;
  const n = a.length;
  const aBytes = n * 4;
  const aPtr = 0;
  const bPtr = align16(aBytes);
  const outPtr = align16(bPtr + aBytes);
  const total = outPtr + n + 4;
  if (!ensureBytes(s, total)) return false;
  s.f32.set(a, 0);
  s.f32.set(b, bPtr >> 2);
  const mode =
    op === "eq" ? 0 : op === "neq" ? 1 : op === "gt" ? 2 : op === "ge" ? 3 : op === "lt" ? 4 : 5;
  s.exports.cmp_f32(aPtr, bPtr, outPtr, n, mode);
  out.set(s.u8.subarray(outPtr, outPtr + n));
  return true;
}
