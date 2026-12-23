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

type GemmFn = (
  a: number,
  b: number,
  c: number,
  m: number,
  k: number,
  n: number,
  aRow: number,
  aCol: number,
  pack: number
) => void;
type GemmByTransposeFn = (a: number, b: number, c: number, m: number, k: number, n: number) => void;
type BinFn = (a: number, b: number, out: number, n: number) => void;
type UnFn = (a: number, out: number, n: number) => void;
type RedFn = (a: number, n: number) => number;
type WhereFn = (cond: number, x: number, y: number, out: number, n: number) => void;
type TrapezoidsFn = (y: number, x: number, out: number, n: number) => void;

type SixIntegersFn = (a: number, b: number, c: number, d: number, e: number, f: number) => void;
type ReflectFn = (
  a: number,
  stride: number,
  n: number,
  c0: number,
  c1: number,
  c2: number,
  c3: number,
  c4: number,
  c5?: number
) => void;

interface SimdExports {
  memory: WebAssembly.Memory;
  gemm_f32: GemmFn;
  gemm_f32_nt: GemmByTransposeFn;
  gemm_f64: GemmFn;
  gemm_f64_nt: GemmByTransposeFn;
  lu_factor_f64: (a: number, piv: number, n: number, t: number) => number;
  lu_solve_f64: (
    lu: number,
    piv: number,
    b: number,
    x: number,
    n: number,
    nrhs: number,
    t: number
  ) => void;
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
  nanmax_f32: RedFn;
  nanmin_f32: RedFn;
  nanmax_f64: RedFn;
  nanmin_f64: RedFn;
  sumsq_centered_f32: (a: number, n: number, mean: number) => number;
  sumsq_f64: RedFn;
  expm1_f32: UnFn;
  log1p_f32: UnFn;
  sinh_f32: UnFn;
  cosh_f32: UnFn;
  exp2_f32: UnFn;
  sign_f32: UnFn;
  logical_u8: (
    a: number,
    b: number,
    out: number,
    n: number,
    either: number,
    both: number,
    flip: number
  ) => void;
  transpose_f32: BinFn;
  cbrt_f32: UnFn;
  atan2_f32: (y: number, x: number, out: number, n: number, yStep: number, xStep: number) => void;
  where_32: WhereFn;
  where_64: WhereFn;
  rotate_f64: (x: number, y: number, n: number, c: number, s: number) => void;
  combine_f64: SixIntegersFn;
  outer_f64: SixIntegersFn;
  dots_f64: SixIntegersFn;
  symv4_f64: SixIntegersFn;
  syr2_f64: (a: number, stride: number, rows: number, d: number, e: number) => void;
  reflect3_rows_f64: ReflectFn;
  reflect3_columns_f64: ReflectFn;
  trapezoids_f32: TrapezoidsFn;
  trapezoids_f64: TrapezoidsFn;
  arange_f32: (out: number, start: number, step: number, n: number) => void;
  cmp_f32: (a: number, b: number, out: number, n: number, mode: number) => void;
  /** 1 where the matrix product kernels save vector registers, which is on x86. */
  few_registers: WebAssembly.Global;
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
  | "exp2"
  | "sign"
  | "cbrt"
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
    gemm_f32: raw["gemm_f32"] as GemmFn,
    gemm_f32_nt: raw["gemm_f32_nt"] as GemmByTransposeFn,
    gemm_f64: raw["gemm_f64"] as GemmFn,
    gemm_f64_nt: raw["gemm_f64_nt"] as GemmByTransposeFn,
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
    euclidean_f64: raw["euclidean_f64"] as SimdExports["euclidean_f64"],
    product_to_euclidean_f64: raw[
      "product_to_euclidean_f64"
    ] as SimdExports["product_to_euclidean_f64"],
    all_finite_f32: raw["all_finite_f32"] as RedFn,
    all_finite_f64: raw["all_finite_f64"] as RedFn,
    max_f32: raw["max_f32"] as RedFn,
    min_f32: raw["min_f32"] as RedFn,
    nanmax_f32: raw["nanmax_f32"] as RedFn,
    nanmin_f32: raw["nanmin_f32"] as RedFn,
    nanmax_f64: raw["nanmax_f64"] as RedFn,
    nanmin_f64: raw["nanmin_f64"] as RedFn,
    sumsq_centered_f32: raw["sumsq_centered_f32"] as SimdExports["sumsq_centered_f32"],
    sumsq_f64: raw["sumsq_f64"] as RedFn,
    expm1_f32: raw["expm1_f32"] as UnFn,
    log1p_f32: raw["log1p_f32"] as UnFn,
    sinh_f32: raw["sinh_f32"] as UnFn,
    cosh_f32: raw["cosh_f32"] as UnFn,
    exp2_f32: raw["exp2_f32"] as UnFn,
    sign_f32: raw["sign_f32"] as UnFn,
    logical_u8: raw["logical_u8"] as SimdExports["logical_u8"],
    transpose_f32: raw["transpose_f32"] as BinFn,
    cbrt_f32: raw["cbrt_f32"] as UnFn,
    atan2_f32: raw["atan2_f32"] as SimdExports["atan2_f32"],
    where_32: raw["where_32"] as WhereFn,
    where_64: raw["where_64"] as WhereFn,
    rotate_f64: raw["rotate_f64"] as SimdExports["rotate_f64"],
    combine_f64: raw["combine_f64"] as SixIntegersFn,
    outer_f64: raw["outer_f64"] as SixIntegersFn,
    dots_f64: raw["dots_f64"] as SixIntegersFn,
    symv4_f64: raw["symv4_f64"] as SixIntegersFn,
    syr2_f64: raw["syr2_f64"] as SimdExports["syr2_f64"],
    reflect3_rows_f64: raw["reflect3_rows_f64"] as ReflectFn,
    reflect3_columns_f64: raw["reflect3_columns_f64"] as ReflectFn,
    trapezoids_f32: raw["trapezoids_f32"] as TrapezoidsFn,
    trapezoids_f64: raw["trapezoids_f64"] as TrapezoidsFn,
    arange_f32: raw["arange_f32"] as SimdExports["arange_f32"],
    cmp_f32: raw["cmp_f32"] as SimdExports["cmp_f32"],
    few_registers: raw["few_registers"] as WebAssembly.Global,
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

/**
 * Run `fn` with the matrix product kernels for x86 (`few`) or for ARM, whatever this machine is.
 * For tests only, like {@link withCpuSimdDisabled}. `fn` must be synchronous.
 */
export function withKernelRegisters<T>(few: boolean, fn: () => T): T {
  const flag = getState()?.exports.few_registers;
  if (flag === undefined) return fn();
  const saved: unknown = flag.value;
  flag.value = few ? 1 : 0;
  try {
    return fn();
  } finally {
    flag.value = saved;
  }
}

/** Copy `len` elements of a float array of either type. */
function copyIn(
  dst: FloatArray,
  dstOff: number,
  src: FloatArray,
  srcOff: number,
  len: number
): void {
  dst.set(srcOff === 0 && src.length === len ? src : src.subarray(srcOff, srcOff + len), dstOff);
}

/**
 * Whether A and B are finite, so that a NaN or infinity in their product C comes from an overflow.
 *
 * The float32 kernels accumulate in float32 and the float64 `NT` kernel adds its terms in lane
 * order, so either can overflow where the TypeScript kernels, which accumulate in float64 in
 * ascending order, stay finite. The callers then return `false` before writing `out`, and the
 * TypeScript path computes the result. The inputs are read only when the result is not finite,
 * and a product with NaN or infinite inputs keeps its SIMD result, because the TypeScript path
 * would be many times slower and could not make it finite.
 */
function inputsAreFinite(
  s: SimdState,
  a: FloatArray,
  aOff: number,
  aLen: number,
  aBlock: number,
  bPtr: number,
  bLen: number
): boolean {
  let finite = allFinite(s, a, bPtr, bLen);
  for (let at = 0; finite && at < aLen; at += aBlock) {
    const len = Math.min(aBlock, aLen - at);
    // Only the last block of a large A is still in WASM memory.
    if (aLen > aBlock) copyIn(viewFor(s, a), 0, a, aOff + at, len);
    finite = allFinite(s, a, 0, len);
  }
  return finite;
}

/** Whether `len` elements at `ptr`, of the same type as `like`, are finite. */
function allFinite(s: SimdState, like: FloatArray, ptr: number, len: number): boolean {
  return like instanceof Float64Array
    ? s.exports.all_finite_f64(ptr, len) !== 0
    : s.exports.all_finite_f32(ptr, len) !== 0;
}

/** The WASM memory as elements of the same type as `like`. */
function viewFor(s: SimdState, like: FloatArray): FloatArray {
  return like instanceof Float64Array ? s.f64 : s.f32;
}

/** Which operand of a product is stored transposed: none, the right one or the left one. */
export type GemmLayout = "NN" | "NT" | "TN";

type FloatArray = Float32Array | Float64Array;

/** Bytes after a product that its kernel may overwrite, because it always stores whole vectors. */
const GEMM_SLACK = 32;

/** Bytes of A that a product by a transposed B copies at once, so that A stays in the caches. */
const A_BLOCK_BYTES = 2 ** 20;

/**
 * Scratch bytes for a packed strip of B, or 0 when the product should run without packing.
 * Packing pays off once B is larger than the caches near the core and its rows are long enough
 * that the strips are far apart in memory.
 */
function packBytes(m: number, k: number, rowBytes: number): number {
  return m >= 16 && rowBytes >= 1024 && k * rowBytes >= 2 ** 19 ? k * 32 : 0;
}

/**
 * Whether no product can overflow: k * max|A| * max|B| is far below the float32 maximum. Reading
 * the inputs is only worth it when they are much smaller than the result.
 */
function inputsAreSmall(
  s: SimdState,
  aLen: number,
  bPtr: number,
  bLen: number,
  k: number
): boolean {
  const { max_f32, min_f32 } = s.exports;
  const a = Math.max(max_f32(0, aLen), -min_f32(0, aLen));
  const b = Math.max(max_f32(bPtr, bLen), -min_f32(bPtr, bLen));
  return k * a * b < 1e38;
}

/**
 * Compute one product, or several of the same shape, of contiguous matrices with WASM SIMD.
 * Product `i` reads A at `aOffsets[i]` and B at `bOffsets[i]`, and the results are stored one
 * after another from `oOff` on. All three arrays have the same type.
 *
 * Returns `false`, without writing to `out`, when the accelerator is unavailable, when the
 * matrices are spread out over their arrays, or when a product overflowed that the TypeScript
 * kernels may still compute. For a batch, any NaN or infinity in the results counts as that.
 */
export function simdGemm(
  layout: GemmLayout,
  a: FloatArray,
  aOffsets: readonly number[],
  b: FloatArray,
  bOffsets: readonly number[],
  out: FloatArray,
  oOff: number,
  m: number,
  k: number,
  n: number
): boolean {
  const s = getState();
  if (s === null) return false;
  const count = aOffsets.length;
  const wide = a instanceof Float64Array;
  const bytes = wide ? 8 : 4;
  let aMin = aOffsets[0] as number;
  let bMin = bOffsets[0] as number;
  let aMax = aMin;
  let bMax = bMin;
  for (let i = 1; i < count; i++) {
    const aOff = aOffsets[i] as number;
    const bOff = bOffsets[i] as number;
    if (aOff < aMin) aMin = aOff;
    else if (aOff > aMax) aMax = aOff;
    if (bOff < bMin) bMin = bOff;
    else if (bOff > bMax) bMax = bOff;
  }
  const aLen = aMax - aMin + m * k;
  const bLen = bMax - bMin + k * n;
  const cLen = count * m * n;
  if (aLen > count * m * k || bLen > count * k * n) return false;
  // Rows of A in WASM memory at a time: whole blocks of the kernel, or all of them
  const fitting = Math.max(4, Math.floor(A_BLOCK_BYTES / (k * bytes)) & -4);
  const rows = layout === "NT" && count === 1 && fitting < m ? fitting : m;
  const aBlock = rows < m ? rows * k : aLen;
  const bPtr = align16(aBlock * bytes);
  const cPtr = align16(bPtr + bLen * bytes);
  const packPtr = align16(cPtr + cLen * bytes + GEMM_SLACK);
  const packed = layout === "NT" ? 0 : packBytes(m, k, n * bytes);
  if (!ensureBytes(s, packPtr + packed)) return false;
  const view = viewFor(s, a);
  copyIn(view, 0, a, aMin, aBlock);
  copyIn(view, bPtr / bytes, b, bMin, bLen);
  const { gemm_f32, gemm_f32_nt, gemm_f64, gemm_f64_nt } = s.exports;
  const aRow = layout === "NN" ? k * bytes : bytes;
  const aCol = layout === "NN" ? bytes : m * bytes;
  const pack = packed > 0 ? packPtr : 0;
  for (let i = 0; i < count; i++) {
    const aAt = ((aOffsets[i] as number) - aMin) * bytes;
    const bAt = bPtr + ((bOffsets[i] as number) - bMin) * bytes;
    const cAt = cPtr + i * m * n * bytes;
    // One call site for each kernel: engines only make calls with a fixed target fast.
    if (layout === "NT") {
      for (let row = 0; row < m; row += rows) {
        const height = Math.min(rows, m - row);
        if (row > 0) copyIn(view, 0, a, aMin + row * k, height * k);
        if (wide) gemm_f64_nt(aAt, bAt, cAt + row * n * bytes, height, k, n);
        else gemm_f32_nt(aAt, bAt, cAt + row * n * bytes, height, k, n);
      }
    } else if (wide) gemm_f64(aAt, bAt, cAt, m, k, n, aRow, aCol, pack);
    else gemm_f32(aAt, bAt, cAt, m, k, n, aRow, aCol, pack);
  }
  // The float64 kernel for NN and TN adds its terms in the order of the TypeScript kernels.
  const exact = wide && layout !== "NT";
  const cheap = !wide && aBlock === aLen && 4 * (aLen + bLen) <= cLen;
  const small = cheap && inputsAreSmall(s, aLen, bPtr, bLen, k);
  if (!exact && !small && !allFinite(s, a, cPtr, cLen)) {
    // One product of a batch may overflow while another has NaN inputs, so look at them singly.
    if (count > 1 || inputsAreFinite(s, a, aMin, aLen, aBlock, bPtr, bLen)) return false;
  }
  out.set(view.subarray(cPtr / bytes, cPtr / bytes + cLen), oOff);
  return true;
}

/**
 * Copy a strided matrix to `dst`, row by row. With `keepTransposed`, a matrix that is contiguous
 * by columns is copied as it is. Returns whether that happened.
 */
function copyMatrixIn(
  dst: Float64Array,
  at: number,
  src: FloatArray,
  offset: number,
  rows: number,
  cols: number,
  rowStride: number,
  colStride: number,
  keepTransposed: boolean
): boolean {
  if ((cols === 1 || colStride === 1) && (rows === 1 || rowStride === cols)) {
    copyIn(dst, at, src, offset, rows * cols);
    return false;
  }
  if (keepTransposed && (rows === 1 || rowStride === 1) && (cols === 1 || colStride === rows)) {
    copyIn(dst, at, src, offset, rows * cols);
    return true;
  }
  let to = at;
  for (let i = 0; i < rows; i++) {
    let from = offset + i * rowStride;
    for (let j = 0; j < cols; j++) {
      dst[to++] = src[from] as number;
      from += colStride;
    }
  }
  return false;
}

/**
 * Compute C[m,n] = A[m,k] @ B[k,n] in float64 with WASM SIMD for operands of any float type and
 * any strides. Every result is summed in ascending order and rounded once to the type of `out`,
 * exactly like the TypeScript kernels do.
 */
export function simdGemmStrided(
  a: FloatArray,
  aOff: number,
  aRow: number,
  aCol: number,
  b: FloatArray,
  bOff: number,
  bRow: number,
  bCol: number,
  out: FloatArray,
  oOff: number,
  m: number,
  k: number,
  n: number
): boolean {
  const s = getState();
  if (s === null) return false;
  const bPtr = align16(m * k * 8);
  const cPtr = align16(bPtr + k * n * 8);
  const packPtr = align16(cPtr + m * n * 8 + GEMM_SLACK);
  const packed = packBytes(m, k, n * 8);
  if (!ensureBytes(s, packPtr + packed)) return false;
  const byColumns = copyMatrixIn(s.f64, 0, a, aOff, m, k, aRow, aCol, true);
  copyMatrixIn(s.f64, bPtr >> 3, b, bOff, k, n, bRow, bCol, false);
  s.exports.gemm_f64(
    0,
    bPtr,
    cPtr,
    m,
    k,
    n,
    byColumns ? 8 : k * 8,
    byColumns ? m * 8 : 8,
    packed > 0 ? packPtr : 0
  );
  out.set(s.f64.subarray(cPtr >> 3, (cPtr >> 3) + m * n), oOff);
  return true;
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
  return simdGemm("NN", a, [aOff], b, [bOff], out, oOff, m, k, n);
}

/** Compute C[m,n] = A[m,k] @ B[n,k]^T in float32 using WASM SIMD. */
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
  return simdGemm("NT", a, [aOff], b, [bOff], out, oOff, m, k, n);
}

/** Compute C[m,n] = A[k,m]^T @ B[k,n] in float32 using WASM SIMD. */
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
  return simdGemm("TN", a, [aOff], b, [bOff], out, oOff, m, k, n);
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
  return simdGemm("NN", a, [aOff], b, [bOff], out, oOff, m, k, n);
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
  return simdGemm("NT", a, [aOff], b, [bOff], out, oOff, m, k, n);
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
  return simdGemm("TN", a, [aOff], b, [bOff], out, oOff, m, k, n);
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
  copyIn(s.f64, 0, a, 0, aLen);
  if (!symmetric) copyIn(s.f64, bPtr >> 3, b, 0, m * k);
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
  copyIn(s.f64, 0, a, 0, n * k);
  copyIn(s.f64, bPtr >> 3, b, 0, m * k);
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
  const tPtr = align16(pivPtr + n * 4);
  if (!ensureBytes(s, tPtr + 32)) return null;
  s.f64.set(a.subarray(0, nn), 0);
  const sign = s.exports.lu_factor_f64(aPtr, pivPtr, n, tPtr);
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
  const tPtr = align16(xPtr + nb * 8);
  if (!ensureBytes(s, tPtr + n * 8)) return false;
  s.f64.set(lu.subarray(0, nn), 0);
  s.i32.set(piv.subarray(0, n), pivPtr >> 2);
  s.f64.set(b.subarray(0, nb), bPtr >> 3);
  s.exports.lu_solve_f64(luPtr, pivPtr, bPtr, xPtr, n, nrhs, tPtr);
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
  const tPtr = align16(xPtr + nb * 8);
  if (!ensureBytes(s, tPtr + 32 + n * 8)) return null;
  s.f64.set(a.subarray(0, nn), 0);
  const sign = s.exports.lu_factor_f64(aPtr, pivPtr, n, tPtr);
  if (sign === 0) return 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(s.f64[i * n + i] as number)) return null;
  }
  s.f64.set(b.subarray(0, nb), bPtr >> 3);
  s.exports.lu_solve_f64(aPtr, pivPtr, bPtr, xPtr, n, nrhs, tPtr);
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

/** Copy `src` to `at` as often as it takes to fill `n` elements, a multiple of its length. */
function copyRepeated<T extends Float32Array | Float64Array | Int32Array | Uint8Array>(
  view: T,
  at: number,
  src: T,
  n: number
): void {
  view.set(src, at);
  for (let done = src.length; done < n; done *= 2) {
    view.copyWithin(at + done, at, at + Math.min(done, n - done));
  }
}

/**
 * Element-wise binary float32 kernel (`add`, `sub`, `mul`, `div`, `max`, `min`). An operand that
 * is shorter than the other one, by a whole factor, repeats.
 */
export function binaryF32(op: SimdBinaryOp, a: Float32Array, b: Float32Array): Float32Array | null {
  const s = getState();
  if (s === null) return null;
  const n = Math.max(a.length, b.length);
  const aPtr = 0;
  const bPtr = align16(n * 4);
  const total = bPtr + n * 4;
  if (!ensureBytes(s, total)) return null;
  copyRepeated(s.f32, 0, a, n);
  copyRepeated(s.f32, bPtr >> 2, b, n);
  const ex = s.exports;
  if (op === "add") ex.add_f32(aPtr, bPtr, aPtr, n);
  else if (op === "sub") ex.sub_f32(aPtr, bPtr, aPtr, n);
  else if (op === "mul") ex.mul_f32(aPtr, bPtr, aPtr, n);
  else if (op === "div") ex.div_f32(aPtr, bPtr, aPtr, n);
  else if (op === "max") ex.max_f32_bin(aPtr, bPtr, aPtr, n);
  else ex.min_f32_bin(aPtr, bPtr, aPtr, n);
  return new Float32Array(s.f32.subarray(0, n));
}

/** The same as {@link binaryF32}, for float64. */
export function binaryF64(op: SimdBinaryOp, a: Float64Array, b: Float64Array): Float64Array | null {
  const s = getState();
  if (s === null) return null;
  const n = Math.max(a.length, b.length);
  const aPtr = 0;
  const bPtr = align16(n * 8);
  const total = bPtr + n * 8;
  if (!ensureBytes(s, total)) return null;
  copyRepeated(s.f64, 0, a, n);
  copyRepeated(s.f64, bPtr >> 3, b, n);
  const ex = s.exports;
  if (op === "add") ex.add_f64(aPtr, bPtr, aPtr, n);
  else if (op === "sub") ex.sub_f64(aPtr, bPtr, aPtr, n);
  else if (op === "mul") ex.mul_f64(aPtr, bPtr, aPtr, n);
  else if (op === "div") ex.div_f64(aPtr, bPtr, aPtr, n);
  else if (op === "max") ex.max_f64(aPtr, bPtr, aPtr, n);
  else ex.min_f64(aPtr, bPtr, aPtr, n);
  return new Float64Array(s.f64.subarray(0, n));
}

/** Replace the start of the scratch memory by the results of a float32 kernel for `a`. */
function runUnaryF32(s: SimdState, op: SimdUnaryF32Op, a: Float32Array): boolean {
  const n = a.length;
  // Some kernels write whole vectors only, so round the size up.
  if (!ensureBytes(s, align16(n * 4))) return false;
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
    case "exp2":
      ex.exp2_f32(0, 0, n);
      break;
    case "sign":
      ex.sign_f32(0, 0, n);
      break;
    case "cbrt":
      ex.cbrt_f32(0, 0, n);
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
  return true;
}

/** Element-wise unary float32 kernel. */
export function unaryF32(op: SimdUnaryF32Op, a: Float32Array): Float32Array | null {
  const s = getState();
  if (s === null || !runUnaryF32(s, op, a)) return null;
  return new Float32Array(s.f32.subarray(0, a.length));
}

/** The same as {@link unaryF32}, for results that go to an existing array, which may be `a`. */
export function simdUnaryF32(op: SimdUnaryF32Op, a: Float32Array, out: Float32Array): boolean {
  const s = getState();
  if (s === null || !runUnaryF32(s, op, a)) return false;
  out.set(s.f32.subarray(0, a.length));
  return true;
}

/** Replace the start of the scratch memory by the results of a float64 kernel for `a`. */
function runUnaryF64(s: SimdState, op: SimdUnaryF64Op, a: Float64Array): boolean {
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
  return true;
}

/** Element-wise unary float64 kernel. */
export function unaryF64(op: SimdUnaryF64Op, a: Float64Array): Float64Array | null {
  const s = getState();
  if (s === null || !runUnaryF64(s, op, a)) return null;
  return new Float64Array(s.f64.subarray(0, a.length));
}

/** The same as {@link unaryF64}, for results that go to an existing array, which may be `a`. */
export function simdUnaryF64(op: SimdUnaryF64Op, a: Float64Array, out: Float64Array): boolean {
  const s = getState();
  if (s === null || !runUnaryF64(s, op, a)) return false;
  out.set(s.f64.subarray(0, a.length));
  return true;
}

/** Element-wise float32 clip: `min(max(a[i], lo), hi)` with NaN propagation. */
export function clipF32(a: Float32Array, lo: number, hi: number): Float32Array | null {
  const s = getState();
  if (s === null) return null;
  const n = a.length;
  if (!ensureBytes(s, n * 4)) return null;
  s.f32.set(a, 0);
  s.exports.clip_f32(0, 0, n, lo, hi);
  return new Float32Array(s.f32.subarray(0, n));
}

/** Element-wise float32 sin/cos via 3-part Cody-Waite reduction (returns null if any |x| > 8192 or non-finite). */
export function sinCosF32(a: Float32Array, isCos: boolean): Float32Array | null {
  const s = getState();
  if (s === null) return null;
  const n = a.length;
  if (!ensureBytes(s, n * 4)) return null;
  s.f32.set(a, 0);
  const ok = s.exports.sincos_f32(0, 0, n, isCos ? 1 : 0);
  if (ok === 0) return null;
  return new Float32Array(s.f32.subarray(0, n));
}

/**
 * Element-wise float32 `atan2(y, x)` for `n` >= 1 elements. An operand of length 1 is
 * used for every element.
 */
export function atan2F32(y: Float32Array, x: Float32Array, n: number): Float32Array | null {
  const s = getState();
  if (s === null) return null;
  const yStep = y.length === 1 ? 0 : 16;
  const xStep = x.length === 1 ? 0 : 16;
  const outPtr = 32;
  const xPtr = xStep === 0 ? 16 : outPtr + align16(n * 4);
  const yPtr = yStep === 0 ? 0 : outPtr;
  if (!ensureBytes(s, outPtr + 2 * align16(n * 4))) return null;
  if (yStep === 0) s.f32.fill(y[0] as number, 0, 4);
  else s.f32.set(y, yPtr >> 2);
  if (xStep === 0) s.f32.fill(x[0] as number, 4, 8);
  else s.f32.set(x, xPtr >> 2);
  s.exports.atan2_f32(yPtr, xPtr, outPtr, n, yStep, xStep);
  return new Float32Array(s.f32.subarray(outPtr >> 2, (outPtr >> 2) + n));
}

/**
 * Elements of `x` where the byte of `cond` is not zero, else of `y`. All three have the same
 * length, which is at least 1.
 */
export function selectWhere<T extends Float32Array | Float64Array | Int32Array>(
  cond: Uint8Array,
  x: T,
  y: T,
  n: number
): T | null {
  const s = getState();
  if (s === null) return null;
  // The kernel works on 32 bytes at a time.
  const bytes = align16(n * x.BYTES_PER_ELEMENT) + 16;
  const condPtr = 2 * bytes;
  if (!ensureBytes(s, condPtr + n + 16)) return null;
  const view = x instanceof Float64Array ? s.f64 : x instanceof Float32Array ? s.f32 : s.i32;
  copyRepeated(view, 0, x, n);
  copyRepeated(view, bytes / x.BYTES_PER_ELEMENT, y, n);
  copyRepeated(s.u8, condPtr, cond, n);
  if (view === s.f64) s.exports.where_64(condPtr, 0, bytes, 0, n);
  else s.exports.where_32(condPtr, 0, bytes, 0, n);
  const out = view.subarray(0, n);
  if (out instanceof Float64Array) return new Float64Array(out) as T;
  return (out instanceof Float32Array ? new Float32Array(out) : new Int32Array(out)) as T;
}

/**
 * First differences of `a`, which holds `outer` blocks of `rows` rows of `inner` elements:
 * every row but the last of a block becomes the next row minus this row. The result is dense too.
 */
export function rowDifferences(
  a: Float32Array | Float64Array,
  outer: number,
  rows: number,
  inner: number
): Float32Array | Float64Array | null {
  const s = getState();
  if (s === null) return null;
  const bytes = a.BYTES_PER_ELEMENT;
  if (!ensureBytes(s, a.length * bytes)) return null;
  const isF32 = a instanceof Float32Array;
  const view = isF32 ? s.f32 : s.f64;
  view.set(a, 0);
  const n = (rows - 1) * inner;
  // The results are written over rows that have been read already.
  for (let block = 0; block < outer; block++) {
    const from = block * rows * inner * bytes;
    const to = block * n * bytes;
    if (isF32) s.exports.sub_f32(from + inner * bytes, from, to, n);
    else s.exports.sub_f64(from + inner * bytes, from, to, n);
  }
  return isF32
    ? new Float32Array(s.f32.subarray(0, outer * n))
    : new Float64Array(s.f64.subarray(0, outer * n));
}

/**
 * Logical operation on the truth of bytes, as 0 or 1. The shorter operand repeats as in
 * {@link binaryF32}.
 */
export function logicalU8(
  op: "and" | "or" | "xor",
  a: Uint8Array,
  b: Uint8Array
): Uint8Array | null {
  const s = getState();
  if (s === null) return null;
  const n = Math.max(a.length, b.length);
  const bPtr = align16(n);
  if (!ensureBytes(s, 2 * bPtr)) return null;
  copyRepeated(s.u8, 0, a, n);
  copyRepeated(s.u8, bPtr, b, n);
  s.exports.logical_u8(
    0,
    bPtr,
    0,
    n,
    op === "or" ? 0 : 1,
    op === "and" ? 0 : 1,
    op === "xor" ? 0 : 1
  );
  return new Uint8Array(s.u8.subarray(0, n));
}

/**
 * The elements of a transposed dense matrix in row-major order, or `null` for any other layout and
 * for small matrices.
 */
export function transpose32(
  data: unknown,
  offset: number,
  shape: readonly number[],
  strides: readonly number[]
): Float32Array | Int32Array | null {
  if (shape.length !== 2 || strides[0] !== 1) return null;
  if (!(data instanceof Float32Array || data instanceof Int32Array)) return null;
  const rows = shape[0] as number;
  const cols = shape[1] as number;
  const n = rows * cols;
  if (strides[1] !== rows || n < 256 || rows < 4 || cols < 4) return null;
  const s = getState();
  if (s === null) return null;
  const outPtr = align16(n * 4);
  if (!ensureBytes(s, outPtr + n * 4)) return null;
  const at = outPtr >> 2;
  // The kernel moves 32-bit lanes and never reads them as numbers.
  const memory = data instanceof Int32Array ? new Int32Array(s.f32.buffer) : s.f32;
  memory.set(data.subarray(offset, offset + n), 0);
  s.exports.transpose_f32(0, outPtr, rows, cols);
  const out =
    memory instanceof Int32Array
      ? new Int32Array(memory.subarray(at, at + n))
      : new Float32Array(memory.subarray(at, at + n));
  const wholeRows = rows & -4;
  const wholeCols = cols & -4;
  for (let r = 0; r < rows; r++) {
    for (let c = r < wholeRows ? wholeCols : 0; c < cols; c++) {
      out[r * cols + c] = data[offset + c * rows + r] as number;
    }
  }
  return out;
}

/** Float32 classification: mode 0 = isnan, 1 = isinf, 2 = isfinite. Gives 0/1 bytes. */
export function classifyF32(a: Float32Array, mode: 0 | 1 | 2): Uint8Array | null {
  const s = getState();
  if (s === null) return null;
  const n = a.length;
  const aPtr = 0;
  const outPtr = align16(n * 4);
  const total = outPtr + n;
  if (!ensureBytes(s, total)) return null;
  s.f32.set(a, 0);
  s.exports.classify_f32(aPtr, outPtr, n, mode);
  return new Uint8Array(s.u8.subarray(outPtr, outPtr + n));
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

/**
 * Largest or smallest value of a non-empty array, skipping NaN. Without any other value the
 * result is the identity, -Infinity for the maximum and Infinity for the minimum. The sign of a
 * zero result is not specified.
 */
export function simdNanExtreme(a: Float32Array | Float64Array, isMax: boolean): number | null {
  const s = getState();
  if (s === null) return null;
  const n = a.length;
  if (!ensureBytes(s, n * a.BYTES_PER_ELEMENT)) return null;
  if (a instanceof Float32Array) {
    s.f32.set(a, 0);
    return isMax ? s.exports.nanmax_f32(0, n) : s.exports.nanmin_f32(0, n);
  }
  s.f64.set(a, 0);
  return isMax ? s.exports.nanmax_f64(0, n) : s.exports.nanmin_f64(0, n);
}

/**
 * Sums of the first `terms` (a positive multiple of 4) terms of the trapezoidal rule:
 * `y[i] + y[i + 1]`, or `(x[i + 1] - x[i]) * (y[i] + y[i + 1]) / 2` when `x` is given. Returns four
 * partial sums followed by the rounding errors made in each of them, or null when unavailable.
 */
export function simdTrapezoids<T extends Float32Array | Float64Array>(
  y: T,
  x: T | null,
  terms: number
): Float64Array | null {
  const s = getState();
  if (s === null) return null;
  const n = terms + 1;
  const bytes = align16(n * y.BYTES_PER_ELEMENT);
  const outPtr = 64;
  const xPtr = x === null ? 0 : outPtr + bytes;
  if (!ensureBytes(s, outPtr + 2 * bytes)) return null;
  const isF32 = y instanceof Float32Array;
  const view = isF32 ? s.f32 : s.f64;
  view.set(y.subarray(0, n), outPtr / y.BYTES_PER_ELEMENT);
  if (x !== null) view.set(x.subarray(0, n), xPtr / y.BYTES_PER_ELEMENT);
  if (isF32) s.exports.trapezoids_f32(outPtr, xPtr, 0, terms);
  else s.exports.trapezoids_f64(outPtr, xPtr, 0, terms);
  return s.f64.slice(0, 8);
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

/** `n` float32 values `f32(start + i * step)`, computed in float64. */
export function arangeF32(n: number, start: number, step: number): Float32Array | null {
  const s = getState();
  if (s === null || !ensureBytes(s, n * 4)) return null;
  s.exports.arange_f32(0, start, step, n);
  return new Float32Array(s.f32.subarray(0, n));
}

/** Element-wise float32 comparison (`eq`, `neq`, `gt`, `ge`, `lt`, `le`) into 0/1 bytes. */
export function compareF32(
  op: "eq" | "neq" | "gt" | "ge" | "lt" | "le",
  a: Float32Array,
  b: Float32Array
): Uint8Array | null {
  const s = getState();
  if (s === null) return null;
  const n = Math.max(a.length, b.length);
  const aBytes = n * 4;
  const aPtr = 0;
  const bPtr = align16(aBytes);
  const outPtr = align16(bPtr + aBytes);
  const total = outPtr + n + 4;
  if (!ensureBytes(s, total)) return null;
  copyRepeated(s.f32, 0, a, n);
  copyRepeated(s.f32, bPtr >> 2, b, n);
  const mode =
    op === "eq" ? 0 : op === "neq" ? 1 : op === "gt" ? 2 : op === "ge" ? 3 : op === "lt" ? 4 : 5;
  s.exports.cmp_f32(aPtr, bPtr, outPtr, n, mode);
  return new Uint8Array(s.u8.subarray(outPtr, outPtr + n));
}

/** Store the results of a kernel, if there are any. */
function store<T extends Float32Array | Float64Array | Uint8Array>(
  out: T,
  results: T | null
): boolean {
  if (results === null) return false;
  out.set(results);
  return true;
}

/** The same as {@link binaryF32}, for tests that pass the output array. */
export function simdBinaryF32(
  op: SimdBinaryOp,
  a: Float32Array,
  b: Float32Array,
  out: Float32Array
): boolean {
  return store(out, binaryF32(op, a, b));
}

/** The same as {@link binaryF64}, for tests that pass the output array. */
export function simdBinaryF64(
  op: SimdBinaryOp,
  a: Float64Array,
  b: Float64Array,
  out: Float64Array
): boolean {
  return store(out, binaryF64(op, a, b));
}

/** The same as {@link clipF32}, for tests that pass the output array. */
export function simdClipF32(a: Float32Array, out: Float32Array, lo: number, hi: number): boolean {
  return store(out, clipF32(a, lo, hi));
}

/** The same as {@link sinCosF32}, for tests that pass the output array. */
export function simdSinCosF32(a: Float32Array, out: Float32Array, isCos: boolean): boolean {
  return store(out, sinCosF32(a, isCos));
}

/** The same as {@link classifyF32}, for tests that pass the output array. */
export function simdClassifyF32(a: Float32Array, out: Uint8Array, mode: 0 | 1 | 2): boolean {
  return store(out, classifyF32(a, mode));
}

/** The same as {@link compareF32}, for tests that pass the output array. */
export function simdCompareF32(
  op: "eq" | "neq" | "gt" | "ge" | "lt" | "le",
  a: Float32Array,
  b: Float32Array,
  out: Uint8Array
): boolean {
  return store(out, compareF32(op, a, b));
}

/** The same as {@link arangeF32}, for tests that pass the output array. */
export function simdArangeF32(out: Float32Array, start: number, step: number): boolean {
  return store(out, arangeF32(out.length, start, step));
}

/** The kernels that work on float64 arrays inside the scratch memory. */
export type MatrixKernels = Pick<
  SimdExports,
  | "rotate_f64"
  | "combine_f64"
  | "outer_f64"
  | "dots_f64"
  | "symv4_f64"
  | "syr2_f64"
  | "reflect3_rows_f64"
  | "reflect3_columns_f64"
>;

/**
 * The first `size` float64 elements of the scratch memory, with undefined contents, and the kernels
 * that work on them. Any other function of this module overwrites or replaces that memory.
 */
export function matrixMemory(
  size: number
): { readonly x: Float64Array; readonly kernels: MatrixKernels } | null {
  const s = getState();
  if (s === null || !ensureBytes(s, size * 8)) return null;
  return { x: s.f64.subarray(0, size), kernels: s.exports };
}
