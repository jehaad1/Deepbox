/**
 * Build the internal CPU WASM SIMD accelerator module (`src/core/backend/cpu_simd_wasm.generated.ts`).
 *
 * Compiles one compact WebAssembly SIMD module containing register-blocked GEMM
 * (NN / NT / TN in f32 and f64), linear algebra factorizations (LU, LU-solve,
 * Cholesky, Householder tridiagonalization), vectorized unary/binary/transcendental
 * kernels, float classification, and reductions.
 *
 * Run after editing this script:
 *   node scripts/build-cpu-simd.mjs
 */

import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import wabtFactory from "wabt";

/**
 * Binary f32x4 kernel: out[i] = a[i] OP b[i].
 */
function binF32(name, simdOp, scalarOp) {
  return `
  (func (export "${name}") (param $a i32) (param $b i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $end4 i32)
    (local.set $end4 (i32.shl (i32.and (local.get $n) (i32.const -16)) (i32.const 2)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $b4
      (loop $l4
        (br_if $b4 (i32.ge_u (local.get $i) (local.get $end4)))
        (v128.store (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i))) (v128.load (i32.add (local.get $b) (local.get $i)))))
        (v128.store offset=16 (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load offset=16 (i32.add (local.get $a) (local.get $i))) (v128.load offset=16 (i32.add (local.get $b) (local.get $i)))))
        (v128.store offset=32 (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load offset=32 (i32.add (local.get $a) (local.get $i))) (v128.load offset=32 (i32.add (local.get $b) (local.get $i)))))
        (v128.store offset=48 (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load offset=48 (i32.add (local.get $a) (local.get $i))) (v128.load offset=48 (i32.add (local.get $b) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 64)))
        (br $l4)
      )
    )
    (block $b1
      (loop $l1
        (br_if $b1 (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i))) (v128.load (i32.add (local.get $b) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l1)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $bt
      (loop $lt
        (br_if $bt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i))
          (${scalarOp} (f32.load (i32.add (local.get $a) (local.get $i))) (f32.load (i32.add (local.get $b) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )`;
}

/**
 * Binary f64x2 kernel: out[i] = a[i] OP b[i].
 */
function binF64(name, simdOp, scalarOp) {
  return `
  (func (export "${name}") (param $a i32) (param $b i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $end4 i32)
    (local.set $end4 (i32.shl (i32.and (local.get $n) (i32.const -8)) (i32.const 3)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -2)) (i32.const 3)))
    (block $b4
      (loop $l4
        (br_if $b4 (i32.ge_u (local.get $i) (local.get $end4)))
        (v128.store (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i))) (v128.load (i32.add (local.get $b) (local.get $i)))))
        (v128.store offset=16 (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load offset=16 (i32.add (local.get $a) (local.get $i))) (v128.load offset=16 (i32.add (local.get $b) (local.get $i)))))
        (v128.store offset=32 (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load offset=32 (i32.add (local.get $a) (local.get $i))) (v128.load offset=32 (i32.add (local.get $b) (local.get $i)))))
        (v128.store offset=48 (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load offset=48 (i32.add (local.get $a) (local.get $i))) (v128.load offset=48 (i32.add (local.get $b) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 64)))
        (br $l4)
      )
    )
    (block $b1
      (loop $l1
        (br_if $b1 (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i))) (v128.load (i32.add (local.get $b) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l1)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 3)))
    (block $bt
      (loop $lt
        (br_if $bt (i32.ge_u (local.get $i) (local.get $end)))
        (f64.store (i32.add (local.get $out) (local.get $i))
          (${scalarOp} (f64.load (i32.add (local.get $a) (local.get $i))) (f64.load (i32.add (local.get $b) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 8)))
        (br $lt)
      )
    )
  )`;
}

/**
 * Unary f32x4 kernel: out[i] = OP(a[i]).
 */
function unF32(name, simdOp, scalarOp) {
  return `
  (func (export "${name}") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $end4 i32)
    (local.set $end4 (i32.shl (i32.and (local.get $n) (i32.const -16)) (i32.const 2)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $b4
      (loop $l4
        (br_if $b4 (i32.ge_u (local.get $i) (local.get $end4)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i)))))
        (v128.store offset=16 (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load offset=16 (i32.add (local.get $a) (local.get $i)))))
        (v128.store offset=32 (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load offset=32 (i32.add (local.get $a) (local.get $i)))))
        (v128.store offset=48 (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load offset=48 (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 64)))
        (br $l4)
      )
    )
    (block $b1
      (loop $l1
        (br_if $b1 (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l1)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $bt
      (loop $lt
        (br_if $bt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i)) (${scalarOp} (f32.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )`;
}

/**
 * Unary f64x2 kernel: out[i] = OP(a[i]).
 */
function unF64(name, simdOp, scalarOp) {
  return `
  (func (export "${name}") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $end4 i32)
    (local.set $end4 (i32.shl (i32.and (local.get $n) (i32.const -8)) (i32.const 3)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -2)) (i32.const 3)))
    (block $b4
      (loop $l4
        (br_if $b4 (i32.ge_u (local.get $i) (local.get $end4)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i)))))
        (v128.store offset=16 (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load offset=16 (i32.add (local.get $a) (local.get $i)))))
        (v128.store offset=32 (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load offset=32 (i32.add (local.get $a) (local.get $i)))))
        (v128.store offset=48 (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load offset=48 (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 64)))
        (br $l4)
      )
    )
    (block $b1
      (loop $l1
        (br_if $b1 (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l1)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 3)))
    (block $bt
      (loop $lt
        (br_if $bt (i32.ge_u (local.get $i) (local.get $end)))
        (f64.store (i32.add (local.get $out) (local.get $i)) (${scalarOp} (f64.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 8)))
        (br $lt)
      )
    )
  )`;
}

// Helpers for the transcendental f32x4 kernels. Each kernel keeps its constants in locals, set
// once before the loop, because V8 builds a splat constant again at every use.
const get = (name) => `(local.get $${name})`;
const set = (name, value) => `(local.set $${name} ${value})`;
const int = (value) => `(i32.const ${value})`;
const addI = (a, b) => `(i32.add ${a} ${b})`;
const f4 = (value) => `(f32x4.splat (f32.const ${value}))`;
const i4 = (value) => `(i32x4.splat (i32.const ${value}))`;
const add = (a, b) => `(f32x4.add ${a} ${b})`;
const sub = (a, b) => `(f32x4.sub ${a} ${b})`;
const mul = (a, b) => `(f32x4.mul ${a} ${b})`;
const div = (a, b) => `(f32x4.div ${a} ${b})`;
const orSign = (value, x) => `(v128.or ${value} (v128.and ${get(x)} ${get("signBit")}))`;
const declare = (names) => names.map((name) => `(local $${name} v128)`).join(" ");
const init = (constants) =>
  Object.entries(constants)
    .map(([name, value]) => set(name, value))
    .join("\n    ");
/** Polynomial in `x` with the named coefficients, lowest order first. */
const poly = (x, names) =>
  names
    .slice(0, -1)
    .reduceRight((sum, name) => add(get(name), mul(get(x), sum)), get(names.at(-1)));

// exp(x) = 2^k * exp(r) with |r| <= ln(2) / 2. Uses the locals k and r.
const EXP_REDUCTION = {
  log2e: f4("1.4426950408889634"),
  ln2Hi: f4("0.693145751953125"),
  ln2Lo: f4("1.428606765330187e-6"),
  bias: i4(127),
  one: f4("1.0"),
  e2: f4("0.5"),
  e3: f4("0.16666667"),
  e4: f4("0.041666668"),
  e5: f4("0.008333334"),
  e6: f4("0.0013888889"),
};
const reduceExp = (x) => `${set("k", `(f32x4.nearest ${mul(x, get("log2e"))})`)}
    ${set("r", sub(sub(x, mul(get("k"), get("ln2Hi"))), mul(get("k"), get("ln2Lo"))))}`;
const POW2K = `(i32x4.shl (i32x4.add (i32x4.trunc_sat_f32x4_s ${get("k")}) ${get("bias")}) (i32.const 23))`;

/** Set the local e to exp(x) for |x| <= 87. */
const setExp = (x) => `${reduceExp(x)}
    ${set("e", mul(poly("r", ["one", "one", "e2", "e3", "e4", "e5", "e6"]), POW2K))}`;

/**
 * Set the local t to exp(x) - 1 for |x| <= 87, as 2^k * (exp(r) - 1) + (2^k - 1), which has no
 * cancellation for small x. Also uses the local e.
 */
const EXPM1_CONSTANTS = { ...EXP_REDUCTION, e7: f4("1.984127e-4") };
const setExpm1 = (x) => `${reduceExp(x)}
    ${set("t", add(get("r"), mul(mul(get("r"), get("r")), poly("r", ["e2", "e3", "e4", "e5", "e6", "e7"]))))}
    ${set("e", POW2K)}
    ${set("t", add(mul(get("e"), get("t")), sub(get("e"), get("one"))))}`;

/**
 * log_b(x) for positive normal x, from x = 2^e * m with m in [sqrt(0.5), sqrt(2)) and the artanh
 * series of ln(m). hi + lo is log_b(2), with hi short enough that e * hi is exact, and scale is
 * log_b(e), left out for the natural logarithm. Powers of two are therefore exact for base 2.
 * Uses the locals adj, m, t and t2.
 */
const LOG_CONSTANTS = {
  rootHalf: i4("0x3f3504f3"),
  mantissa: i4("0x007fffff"),
  one: f4("1.0"),
  l1: f4("0.33333334"),
  l2: f4("0.2"),
  l3: f4("0.14285715"),
  l4: f4("0.11111111"),
};
const LOG_LOCALS = ["adj", "m", "t", "t2"];
const logOf = (x, hi, lo, scale) => {
  const series = mul(add(get("t"), get("t")), poly("t2", ["one", "l1", "l2", "l3", "l4"]));
  return {
    steps: `${set("adj", `(i32x4.sub ${x} ${get("rootHalf")})`)}
    ${set("m", `(i32x4.add (v128.and ${get("adj")} ${get("mantissa")}) ${get("rootHalf")})`)}
    ${set("t", div(sub(get("m"), get("one")), add(get("m"), get("one"))))}
    ${set("t2", mul(get("t"), get("t")))}
    ${set("adj", `(f32x4.convert_i32x4_s (i32x4.shr_s ${get("adj")} (i32.const 23)))`)}`,
    value: add(
      mul(get("adj"), get(hi)),
      add(mul(get("adj"), get(lo)), scale === undefined ? series : mul(series, get(scale)))
    ),
  };
};

const LN2 = { hi: f4("0.693145751953125"), lo: f4("1.428606765330187e-6") };
const SIGN_BIT = { signBit: i4("0x80000000") };
const LOG1P = {
  steps: `${logOf(get("u"), "hi", "lo").steps}
    ${set("b", sub(get("u"), get("one")))}`,
  value: orSign(
    add(
      logOf(get("u"), "hi", "lo").value,
      div(add(sub(get("one"), sub(get("u"), get("b"))), sub(get("x"), get("b"))), get("u"))
    ),
    "x"
  ),
};

/**
 * Guarded unary f32x4 kernel: `fast` runs on four values when `guard` holds for all of them,
 * otherwise `safe` runs on each. `fast.value` may read `x` and every local set by `fast.steps`.
 */
function guardedKernel({ name, params = "", constants, locals, guard, fast, safe }) {
  const lane = (offset) =>
    `(f32.store offset=${offset} (i32.add (local.get $out) (local.get $i)) ${safe(`(f32.load offset=${offset} (i32.add (local.get $a) (local.get $i)))`)})`;
  return `  (func (export "${name}") (param $a i32) (param $out i32) (param $n i32) ${params}
    (local $i i32) (local $end i32) (local $x v128) ${declare([...locals, ...Object.keys(constants)])}
    ${init(constants)}
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $x (v128.load (i32.add (local.get $a) (local.get $i))))
        (if (i32x4.all_true ${guard})
          (then
            ${fast.steps}
            (v128.store (i32.add (local.get $out) (local.get $i)) ${fast.value})
          )
          (else
            ${[0, 4, 8, 12].map(lane).join("\n            ")}
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        ${lane(0)}
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )
`;
}

/**
 * all_finite_<type>(ptr, n): 1 when none of the n values is NaN or infinite, otherwise 0.
 * x - x is +0 for a finite x and NaN otherwise, so OR-ing the differences leaves no bit set
 * exactly when every value is finite, with no risk of overflow.
 */
function allFinite(type, shift) {
  const vec = type === "f32" ? "f32x4" : "f64x2";
  const at = (offset, op) => `(${op} offset=${offset} (i32.add (local.get $a) (local.get $i)))`;
  const difference = (offset) =>
    `(${vec}.sub (local.tee $v ${at(offset, "v128.load")}) (local.get $v))`;
  return `(func (export "all_finite_${type}") (param $a i32) (param $n i32) (result i32)
    (local $i i32) (local $end i32) (local $v v128) (local $acc v128) (local $x ${type})
    (local.set $end (i32.and (i32.shl (local.get $n) (i32.const ${shift})) (i32.const -64)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $acc (v128.or (local.get $acc)
          (v128.or
            (v128.or ${difference(0)} ${difference(16)})
            (v128.or ${difference(32)} ${difference(48)}))))
        (local.set $i (i32.add (local.get $i) (i32.const 64)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const ${shift})))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $x ${at(0, `${type}.load`)})
        (local.set $acc (v128.or (local.get $acc) (${vec}.splat (${type}.sub (local.get $x) (local.get $x)))))
        (local.set $i (i32.add (local.get $i) (i32.const ${1 << shift})))
        (br $lt)
      )
    )
    (i32.eqz (v128.any_true (local.get $acc)))
  )`;
}

/**
 * euclidean_f64(a, b, out, n, k, m, symmetric): out[i, j] = |a_i - b_j| for the rows of A[n, k]
 * and B[m, k], summed from the squared differences, two rows of A by four rows of B at a time.
 * The indexes of a block are clamped to the last row, so the edges compute a row again instead of
 * needing blocks of other sizes. When symmetric is 1, A and B are the same matrix: only the
 * blocks from the diagonal on are computed, and each distance is stored twice.
 */
function euclideanF64() {
  const rows = [0, 1];
  const cols = [0, 1, 2, 3];
  const pairs = rows.flatMap((r) => cols.map((c) => [r, c]));
  const each = (list, fn) => list.map(fn).join("\n            ");
  const vectors = [...pairs.map(([r, c]) => `s${r}${c}`), "x0", "x1", "y", "d"];
  const ints = "i i1 j p end a0 a1 o0 o1 b0 b1 b2 b3 j1 j2 j3".split(" ");
  const clamp = (value, count) => {
    const last = `(i32.sub ${get(count)} ${int(1)})`;
    return `(select ${value} ${last} (i32.lt_s ${value} ${last}))`;
  };
  const rowBytes = `(i32.shl ${get("k")} ${int(3)})`;
  const column = (c) => (c === 0 ? "j" : `j${c}`);
  const startRow = (r, index) => `${set(`a${r}`, addI(get("a"), `(i32.mul ${index} ${rowBytes})`))}
        ${set(`o${r}`, outRow(index))}`;
  const accumulate = (r, c) => `${set("d", `(f64x2.sub ${get(`x${r}`)} ${get("y")})`)}
            ${set(`s${r}${c}`, `(f64x2.add ${get(`s${r}${c}`)} (f64x2.mul ${get("d")} ${get("d")}))`)}`;
  const step = (load) => {
    const at = (base) => `(${load} ${addI(get(base), get("p"))})`;
    return `${each(rows, (r) => set(`x${r}`, at(`a${r}`)))}
            ${each(cols, (c) => `${set("y", at(`b${c}`))} ${each(rows, (r) => accumulate(r, c))}`)}`;
  };
  const LOW_LANES = "0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23";
  const HIGH_LANES = "8 9 10 11 12 13 14 15 24 25 26 27 28 29 30 31";
  const cell = (row, col) => addI(row, `(i32.shl ${col} ${int(3)})`);
  const finish = (r, c) => {
    const both = `${get(`s${r}${c}`)} ${get(`s${r}${c + 1}`)}`;
    const store = (lane) =>
      `(v128.store64_lane ${lane} ${cell(get(`o${r}`), get(column(c + lane)))} ${get(`s${r}${c}`)})`;
    return `${set(`s${r}${c}`, `(f64x2.sqrt (f64x2.add (i8x16.shuffle ${LOW_LANES} ${both}) (i8x16.shuffle ${HIGH_LANES} ${both})))`)}
            ${store(0)}
            ${store(1)}`;
  };
  const outRow = (index) => addI(get("out"), `(i32.mul ${index} (i32.shl ${get("m")} ${int(3)}))`);
  const mirror = (r, c) =>
    `(v128.store64_lane ${c & 1} ${cell(outRow(get(column(c))), get(r === 0 ? "i" : "i1"))} ${get(`s${r}${c & 2}`)})`;
  return `(func (export "euclidean_f64") (param $a i32) (param $b i32) (param $out i32) (param $n i32) (param $k i32) (param $m i32) (param $symmetric i32)
    ${ints.map((name) => `(local $${name} i32)`).join(" ")}
    ${declare(vectors)}
    ${set("end", `(i32.shl (i32.and ${get("k")} ${int(-2)}) ${int(3)})`)}
    (block $di
      (loop $li
        (br_if $di (i32.ge_s ${get("i")} ${get("n")}))
        ${startRow(0, get("i"))}
        ${set("i1", clamp(addI(get("i"), int(1)), "n"))}
        ${startRow(1, get("i1"))}
        ${set("j", `(i32.mul (i32.and ${get("i")} ${int(-4)}) ${get("symmetric")})`)}
        (block $dj
          (loop $lj
            (br_if $dj (i32.ge_s ${get("j")} ${get("m")}))
            ${each([1, 2, 3], (c) => set(column(c), clamp(addI(get("j"), int(c)), "m")))}
            ${each(cols, (c) => set(`b${c}`, addI(get("b"), `(i32.mul ${get(column(c))} ${rowBytes})`)))}
            ${each(pairs, ([r, c]) => set(`s${r}${c}`, "(v128.const i64x2 0 0)"))}
            ${set("p", int(0))}
            (block $dp
              (loop $lp
                (br_if $dp (i32.ge_u ${get("p")} ${get("end")}))
                ${step("v128.load")}
                ${set("p", addI(get("p"), int(16)))}
                (br $lp)
              )
            )
            (if (i32.and ${get("k")} ${int(1)}) (then ${step("v128.load64_zero")}))
            ${each(rows, (r) => each([0, 2], (c) => finish(r, c)))}
            (if ${get("symmetric")} (then ${each(pairs, ([r, c]) => mirror(r, c))}))
            ${set("j", addI(get("j"), int(4)))}
            (br $lj)
          )
        )
        ${set("i", addI(get("i"), int(2)))}
        (br $li)
      )
    )
  )`;
}

const range = (count) => [...Array(count).keys()];
const lines = (list, fn) => list.map(fn).join("\n");
const mulI = (a, b) => `(i32.mul ${a} ${b})`;
const locals = (type, names) => names.map((name) => `(local $${name} ${type})`).join(" ");
/** Add a number or another local to an i32 local. */
const step = (name, by) => set(name, addI(get(name), typeof by === "number" ? int(by) : get(by)));
/** Run `body`, which has to lower `counter`, while the counter is at least `least`. */
const whileAtLeast = (counter, least, body) => `(if (i32.ge_s ${get(counter)} ${int(least)})
      (then (loop $again
        ${body}
        (br_if $again (i32.ge_s ${get(counter)} ${int(least)})))))`;
const elementType = (type) => {
  const bytes = type === "f32" ? 4 : 8;
  const vec = type === "f32" ? "f32x4" : "f64x2";
  return {
    bytes,
    lanes: 16 / bytes,
    shift: Math.log2(bytes),
    splat: `v128.load${bytes * 8}_splat`,
    /** sum += x * y, rounded twice like every other kernel. */
    madd: (sum, x, y) => set(sum, `(${vec}.add ${get(sum)} (${vec}.mul ${x} ${y}))`),
    /** Every lane set to lane `i` of `x`. ARM engines fold this into the multiplication. */
    lane: (x, i) =>
      `(i8x16.shuffle ${range(16)
        .map((b) => i * bytes + (b % bytes))
        .join(" ")} ${get(x)} ${get(x)})`,
    loadOne: `v128.load${bytes * 8}_zero`,
    loadLane: `v128.load${bytes * 8}_lane`,
    storeLane: `v128.store${bytes * 8}_lane`,
    /** Set `to` to the sums of the lanes of each input, added pair by pair. Uses x and y0. */
    laneSums: (names, to) => {
      const every2nd = (first) =>
        range(16)
          .map((b) => 2 * bytes * Math.floor(b / bytes) + first * bytes + (b % bytes))
          .join(" ");
      const pairs = (x, y) =>
        `(${vec}.add (i8x16.shuffle ${every2nd(0)} ${x} ${y}) (i8x16.shuffle ${every2nd(1)} ${x} ${y}))`;
      const [low, high] = [names.slice(0, 2), names.slice(2)].map((two) => two.map(get));
      return names.length === 2
        ? set(to, pairs(...low))
        : `${set("x", pairs(...low))} ${set("y0", pairs(...high))} ${set(to, pairs(get("x"), get("y0")))}`;
    },
  };
};

/** Loop over n >= 1 elements in whole vectors. The caller leaves room for up to 15 bytes more. */
const wholeVectors = (body) => `(loop $l
      ${body}
      (br_if $l (i32.gt_s (local.tee $n (i32.sub (local.get $n) (i32.const 4))) (i32.const 0))))`;

/**
 * A loop over `$n` float64 elements, whose byte offset is `$j`. `body` receives functions that
 * load from and store to `base + $j`. It runs on eight elements at a time, then on two, then on
 * the last one, always with the same operations, so that every element gets the same bits.
 */
function elementLoop(body) {
  const place = (base, offset) => `offset=${offset} ${addI(get(base), get("j"))}`;
  const vector = (offset) =>
    body(
      (base) => `(v128.load ${place(base, offset)})`,
      (base, value) => `(v128.store ${place(base, offset)} ${value})`
    );
  const loop = (
    count,
    content
  ) => `${set("end", `(i32.shl (i32.and ${get("n")} ${int(-count)}) ${int(3)})`)}
      (if (i32.lt_u ${get("j")} ${get("end")}) (then (loop $elements
        ${content}
        ${step("j", count * 8)}
        (br_if $elements (i32.lt_u ${get("j")} ${get("end")})))))`;
  return `${set("j", int(0))}
      ${loop(
        8,
        lines(range(4), (i) => vector(16 * i))
      )}
      ${loop(2, vector(0))}
      (if (i32.and ${get("n")} ${int(1)}) (then ${body(
        (base) => `(v128.load64_zero ${place(base, 0)})`,
        (base, value) => `(v128.store64_lane offset=0 0 ${addI(get(base), get("j"))} ${value})`
      )}))`;
}

const splatF64 = (value) => `(f64x2.splat ${value})`;
const [addF64, subF64, mulF64] = ["add", "sub", "mul"].map(
  (name) => (a, b) => `(f64x2.${name} ${a} ${b})`
);
/** Repeat `body` while `$rows` is at least `count`. */
const rowLoop = (label, count, body) => `(block $${label}End (loop $${label}
      (br_if $${label}End (i32.lt_s ${get("rows")} ${int(count)}))
      ${body}
      ${step("rows", -count)}
      (br $${label})))`;

/** rotate_f64(x, y, n, c, s): (x, y) = (c x + s y, c y - s x). */
function rotateF64() {
  return `(func (export "rotate_f64") (param $x i32) (param $y i32) (param $n i32) (param $c f64) (param $s f64)
    ${locals("i32", ["j", "end"])} ${declare(["vc", "vs", "a", "b"])}
    ${set("vc", splatF64(get("c")))} ${set("vs", splatF64(get("s")))}
    ${elementLoop((load, store) => {
      const [a, b, c, s] = ["a", "b", "vc", "vs"].map(get);
      return `${set("a", load("x"))} ${set("b", load("y"))}
        ${store("x", addF64(mulF64(a, c), mulF64(b, s)))}
        ${store("y", subF64(mulF64(b, c), mulF64(a, s)))}`;
    })}
  )`;
}

/** combine_f64(v, a, stride, rows, n, out): out += v[0] a[0] + v[1] a[1] ..., added row by row. */
function combineF64() {
  const block = (
    count
  ) => `${lines(range(count), (r) => set(`v${r}`, splatF64(`(f64.load offset=${8 * r} ${get("v")})`)))}
      ${lines(range(count).slice(1), (r) => set(`a${r}`, addI(get(r === 1 ? "a" : `a${r - 1}`), get("stride"))))}
      ${elementLoop((load, store) =>
        store(
          "out",
          range(count).reduce(
            (sum, r) => addF64(sum, mulF64(get(`v${r}`), load(r === 0 ? "a" : `a${r}`))),
            load("out")
          )
        )
      )}
      ${step("v", 8 * count)}
      ${set("a", addI(get(count === 1 ? "a" : `a${count - 1}`), get("stride")))}`;
  return `(func (export "combine_f64") (param $v i32) (param $a i32) (param $stride i32) (param $rows i32) (param $n i32) (param $out i32)
    ${locals("i32", ["j", "end", "a1", "a2", "a3"])} ${declare(range(4).map((r) => `v${r}`))}
    ${rowLoop("four", 4, block(4))}
    ${rowLoop("one", 1, block(1))}
  )`;
}

/** outer_f64(v, w, a, stride, rows, n): row i of a += v[i] w. */
function outerF64() {
  return `(func (export "outer_f64") (param $v i32) (param $w i32) (param $a i32) (param $stride i32) (param $rows i32) (param $n i32)
    ${locals("i32", ["j", "end"])} ${declare(["f"])}
    ${rowLoop(
      "row",
      1,
      `${set("f", splatF64(`(f64.load ${get("v")})`))}
      ${elementLoop((load, store) => store("a", addF64(load("a"), mulF64(get("f"), load("w")))))}
      ${step("v", 8)} ${step("a", "stride")}`
    )}
  )`;
}

/**
 * dots_f64(v, a, stride, rows, n, out): out[i] = the dot product of v and row i of a. Every sum is
 * taken in order; several rows at a time hide the latency of the additions.
 */
function dotsF64() {
  const block = (count) => {
    const pairs = range(count / 2);
    const row = (r) => (r === 0 ? "a" : `a${r}`);
    return `${lines(range(count).slice(1), (r) => set(row(r), addI(get(row(r - 1)), get("stride"))))}
      ${lines(pairs, (p) => set(`s${p}`, "(v128.const i64x2 0 0)"))}
      ${set("j", int(0))}
      (if ${get("end")} (then (loop $elements
        ${set("x", `(v128.load64_splat ${addI(get("v"), get("j"))})`)}
        ${lines(pairs, (p) => {
          const at = (r) => addI(get(row(r)), get("j"));
          return set(
            `s${p}`,
            addF64(
              get(`s${p}`),
              mulF64(
                get("x"),
                `(v128.load64_lane 1 ${at(2 * p + 1)} (v128.load64_zero ${at(2 * p)}))`
              )
            )
          );
        })}
        ${step("j", 8)}
        (br_if $elements (i32.lt_u ${get("j")} ${get("end")})))))
      ${lines(pairs, (p) => `(v128.store offset=${16 * p} ${get("out")} ${get(`s${p}`)})`)}
      ${step("out", 8 * count)}
      ${set("a", addI(get(row(count - 1)), get("stride")))}`;
  };
  return `(func (export "dots_f64") (param $v i32) (param $a i32) (param $stride i32) (param $rows i32) (param $n i32) (param $out i32)
    ${locals("i32", [
      "j",
      "end",
      ...range(8)
        .slice(1)
        .map((r) => `a${r}`),
    ])}
    ${declare(["x", ...range(4).map((p) => `s${p}`)])}
    ${set("end", `(i32.shl ${get("n")} ${int(3)})`)}
    ${rowLoop("eight", 8, block(8))}
    ${rowLoop("two", 2, block(2))}
    (if ${get("rows")} (then
      ${set("s0", "(v128.const i64x2 0 0)")} ${set("j", int(0))}
      (if ${get("end")} (then (loop $elements
        ${set("s0", addF64(get("s0"), mulF64(`(v128.load64_zero ${addI(get("v"), get("j"))})`, `(v128.load64_zero ${addI(get("a"), get("j"))})`)))}
        ${step("j", 8)}
        (br_if $elements (i32.lt_u ${get("j")} ${get("end")})))))
      (v128.store64_lane 0 ${get("out")} ${get("s0")})))
  )`;
}

/**
 * symv4_f64(a, stride, n, d, e, out): for four rows of a, whose dot products with d go to out in
 * order of the elements, and e += d[n + r] times row r. n is a multiple of 4.
 */
function symv4F64() {
  const rows = range(4);
  const zip = (x, y, high) => {
    const lane = (first) =>
      range(8)
        .map((b) => first + b)
        .join(" ");
    return `(i8x16.shuffle ${lane(high ? 8 : 0)} ${lane(high ? 24 : 16)} ${get(x)} ${get(y)})`;
  };
  const row = (r) => (r === 0 ? "a" : `a${r}`);
  return `(func (export "symv4_f64") (param $a i32) (param $stride i32) (param $n i32) (param $d i32) (param $e i32) (param $out i32)
    ${locals("i32", ["j", "end", "a1", "a2", "a3"])}
    ${declare(["dd", "ee", "s0", "s1", ...rows.flatMap((r) => [`f${r}`, `z${r}`])])}
    ${set("end", `(i32.shl ${get("n")} ${int(3)})`)}
    ${lines(rows, (r) => set(`f${r}`, `(v128.load64_splat offset=${8 * r} ${addI(get("d"), get("end"))})`))}
    ${lines([1, 2, 3], (r) => set(row(r), addI(get(row(r - 1)), get("stride"))))}
    (if ${get("end")} (then (loop $elements
      ${set("dd", `(v128.load ${addI(get("d"), get("j"))})`)}
      ${set("ee", `(v128.load ${addI(get("e"), get("j"))})`)}
      ${lines(
        rows,
        (r) => `${set(`z${r}`, `(v128.load ${addI(get(row(r)), get("j"))})`)}
        ${set("ee", addF64(get("ee"), mulF64(get(`z${r}`), get(`f${r}`))))}
        ${set(`z${r}`, mulF64(get(`z${r}`), get("dd")))}`
      )}
      (v128.store ${addI(get("e"), get("j"))} ${get("ee")})
      ${lines([0, 1], (p) => set(`s${p}`, addF64(addF64(get(`s${p}`), zip(`z${2 * p}`, `z${2 * p + 1}`, false)), zip(`z${2 * p}`, `z${2 * p + 1}`, true))))}
      ${step("j", 16)}
      (br_if $elements (i32.lt_u ${get("j")} ${get("end")})))))
    (v128.store ${get("out")} ${get("s0")})
    (v128.store offset=16 ${get("out")} ${get("s1")})
  )`;
}

/** syr2_f64(a, stride, rows, d, e): row i of the lower triangle of a loses d[i] e + e[i] d. */
function syr2F64() {
  return `(func (export "syr2_f64") (param $a i32) (param $stride i32) (param $rows i32) (param $d i32) (param $e i32)
    ${locals("i32", ["j", "end", "n"])} ${declare(["f", "g"])}
    ${rowLoop(
      "row",
      1,
      `${set("f", `(v128.load64_splat ${addI(get("d"), `(i32.shl ${get("n")} ${int(3)})`)})`)}
      ${set("g", `(v128.load64_splat ${addI(get("e"), `(i32.shl ${get("n")} ${int(3)})`)})`)}
      ${step("n", 1)}
      ${elementLoop((load, store) =>
        store(
          "a",
          subF64(subF64(load("a"), mulF64(get("f"), load("e"))), mulF64(get("g"), load("d")))
        )
      )}
      ${step("a", "stride")}`
    )}
  )`;
}

/**
 * reflect3_rows_f64(a, stride, n, p0, p1, p2, q0, q1, q2): p = p0 row 0 + p1 row 1 + p2 row 2, and
 * row i -= q_i p.
 * reflect3_columns_f64(a, stride, rows, p0, p1, p2, q1, q2): the same for three neighboring
 * columns, with q0 = 1. The number of rows is even.
 */
function reflect3F64() {
  const f64s = (names) => names.map((name) => `(param $${name} f64)`).join(" ");
  const splats = (names) => lines(names, (name) => set(`v${name}`, splatF64(get(name))));
  const lane = (first) =>
    range(8)
      .map((b) => first + b)
      .join(" ");
  const zip = (high) =>
    `(i8x16.shuffle ${lane(high ? 8 : 0)} ${lane(high ? 24 : 16)} ${get("u")} ${get("w")})`;
  const byRow = ["p0", "p1", "p2", "q0", "q1", "q2"];
  const byColumn = ["p0", "p1", "p2", "q1", "q2"];
  const v = (name) => get(`v${name}`);
  return `(func (export "reflect3_rows_f64") (param $a i32) (param $stride i32) (param $n i32) ${f64s(byRow)}
    ${locals("i32", ["j", "end", "b", "c"])} ${declare([...byRow.map((name) => `v${name}`), "x", "y", "z", "p"])}
    ${splats(byRow)}
    ${set("b", addI(get("a"), get("stride")))} ${set("c", addI(get("b"), get("stride")))}
    ${elementLoop((load, store) => {
      const [x, y, z, p] = ["x", "y", "z", "p"].map(get);
      return `${set("x", load("a"))} ${set("y", load("b"))} ${set("z", load("c"))}
        ${set("p", addF64(addF64(mulF64(v("p0"), x), mulF64(v("p1"), y)), mulF64(v("p2"), z)))}
        ${store("a", subF64(x, mulF64(p, v("q0"))))}
        ${store("b", subF64(y, mulF64(p, v("q1"))))}
        ${store("c", subF64(z, mulF64(p, v("q2"))))}`;
    })}
  )
  (func (export "reflect3_columns_f64") (param $a i32) (param $stride i32) (param $rows i32) ${f64s(byColumn)}
    (local $b i32) ${declare([...byColumn.map((name) => `v${name}`), "u", "w", "x", "y", "z", "p"])}
    ${splats(byColumn)}
    ${rowLoop(
      "pair",
      2,
      `${set("b", addI(get("a"), get("stride")))}
      ${set("u", `(v128.load ${get("a")})`)} ${set("w", `(v128.load ${get("b")})`)}
      ${set("x", zip(false))} ${set("y", zip(true))}
      ${set("z", `(v128.load64_lane offset=16 1 ${get("b")} (v128.load64_zero offset=16 ${get("a")}))`)}
      ${set("p", addF64(addF64(mulF64(v("p0"), get("x")), mulF64(v("p1"), get("y"))), mulF64(v("p2"), get("z"))))}
      ${set("u", subF64(get("x"), get("p")))}
      ${set("w", subF64(get("y"), mulF64(get("p"), v("q1"))))}
      ${set("z", subF64(get("z"), mulF64(get("p"), v("q2"))))}
      (v128.store ${get("a")} ${zip(false)}) (v128.store ${get("b")} ${zip(true)})
      (v128.store64_lane offset=16 0 ${get("a")} ${get("z")})
      (v128.store64_lane offset=16 1 ${get("b")} ${get("z")})
      ${set("a", addI(get("b"), get("stride")))}`
    )}
  )`;
}

/**
 * logical_u8(a, b, out, n, either, both, flip): with x and y set where a and b are zero, stores
 * ((x | y) & either) ^ ((x & y) & both) ^ flip. That is AND for (1, 0, 1), OR for (0, 1, 1) and
 * XOR for (1, 1, 0). Works on 16 bytes at a time.
 */
function logicalU8() {
  const zero = (ptr) => `(i8x16.eq (v128.load ${get(ptr)}) ${get("zero")})`;
  const mask = (name) => `(i8x16.splat ${get(name)})`;
  return `(func (export "logical_u8") (param $a i32) (param $b i32) (param $out i32) (param $n i32) (param $either i32) (param $both i32) (param $flip i32)
    ${declare(["x", "y", "zero"])}
    (loop $l
      ${set("x", zero("a"))}
      ${set("y", zero("b"))}
      (v128.store ${get("out")} (v128.xor
        (v128.xor
          (v128.and (v128.or ${get("x")} ${get("y")}) ${mask("either")})
          (v128.and (v128.and ${get("x")} ${get("y")}) ${mask("both")}))
        ${mask("flip")}))
      ${step("a", 16)} ${step("b", 16)} ${step("out", 16)}
      (br_if $l (i32.gt_s (local.tee $n (i32.sub (local.get $n) (i32.const 16))) (i32.const 0))))
  )`;
}

/**
 * transpose_f32(a, out, rows, cols): out, of shape (rows, cols), becomes the transpose of a, in
 * blocks of 4 by 4. The caller handles the last rows % 4 rows and cols % 4 columns.
 */
function transposeF32() {
  const row = (base, stride, k) => range(k).reduce((ptr) => addI(ptr, get(stride)), get(base));
  const pairs = (first, x, y) => {
    const lanes = [first, first + 4, first + 1, first + 5];
    const bytes = lanes.flatMap((lane) => range(4).map((b) => lane * 4 + b)).join(" ");
    return `(i8x16.shuffle ${bytes} ${get(x)} ${get(y)})`;
  };
  return `(func (export "transpose_f32") (param $a i32) (param $out i32) (param $rows i32) (param $cols i32)
    ${locals("i32", ["aRow", "outRow", "left", "from", "to"])}
    ${declare(["r0", "r1", "r2", "r3", "p0", "p1", "p2", "p3"])}
    ${set("aRow", `(i32.shl ${get("rows")} ${int(2)})`)}
    ${set("outRow", `(i32.shl ${get("cols")} ${int(2)})`)}
    (loop $strips
      ${set("left", get("rows"))} ${set("from", get("a"))} ${set("to", get("out"))}
      (loop $blocks
        ${lines(range(4), (k) => set(`r${k}`, `(v128.load ${row("from", "aRow", k)})`))}
        ${set("p0", pairs(0, "r0", "r2"))} ${set("p1", pairs(0, "r1", "r3"))}
        ${set("p2", pairs(2, "r0", "r2"))} ${set("p3", pairs(2, "r1", "r3"))}
        (v128.store ${row("to", "outRow", 0)} ${pairs(0, "p0", "p1")})
        (v128.store ${row("to", "outRow", 1)} ${pairs(2, "p0", "p1")})
        (v128.store ${row("to", "outRow", 2)} ${pairs(0, "p2", "p3")})
        (v128.store ${row("to", "outRow", 3)} ${pairs(2, "p2", "p3")})
        ${step("from", 16)}
        ${set("to", addI(get("to"), `(i32.shl ${get("outRow")} ${int(2)})`))}
        (br_if $blocks (i32.ge_s (local.tee $left (i32.sub ${get("left")} ${int(4)})) ${int(4)})))
      ${set("a", addI(get("a"), `(i32.shl ${get("aRow")} ${int(2)})`))}
      ${step("out", 16)}
      (br_if $strips (i32.ge_s (local.tee $cols (i32.sub ${get("cols")} ${int(4)})) ${int(4)})))
  )`;
}

/** sign_f32(a, out, n): 1 or -1 with the sign of a, 0 for a zero of either sign, NaN for NaN. */
function signF32() {
  return `(func (export "sign_f32") (param $a i32) (param $out i32) (param $n i32)
    ${declare(["x", "one", "zero", "signBit"])}
    ${init({ one: f4("1"), zero: f4("0"), ...SIGN_BIT })}
    ${wholeVectors(`${set("x", `(v128.load ${get("a")})`)}
      (v128.store ${get("out")} (v128.bitselect
        ${orSign(get("one"), "x")}
        ${add(get("x"), get("zero"))}
        (f32x4.gt (f32x4.abs ${get("x")}) ${get("zero")})))
      ${step("a", 16)} ${step("out", 16)}`)}
  )`;
}

/**
 * cbrt_f32(a, out, n): the algorithm of FreeBSD's cbrt in float64, which V8 uses for Math.cbrt, so
 * the results have the same bits there. A third of the exponent and leading mantissa bits gives
 * the first estimate; a polynomial and one Newton step refine it.
 */
function cbrtF32() {
  const f8 = (value) => `(f64x2.splat (f64.const ${value}))`;
  const i8 = (value) => `(i64x2.splat (i64.const ${value}))`;
  const [plus, minus, times, over] = ["add", "sub", "mul", "div"].map(
    (name) => (a, b) => `(f64x2.${name} ${a} ${b})`
  );
  const constants = {
    p0: f8("1.87595182427177009643"),
    p1: f8("-1.88497979543377169875"),
    p2: f8("1.621429720105354466140"),
    p3: f8("-0.758397934778766047437"),
    p4: f8("0.145996192886612446982"),
    // Bits of 2^52: OR-ing an integer below 2^32 gives 2^52 plus that integer.
    magic: i8("0x4330000000000000"),
    // 2^52 - 0.5, and 2^52 + 715094163, whose low word corrects the exponent bias.
    less: f8("4503599627370495.5"),
    more: f8("4503600342464659"),
    third: f8("0.3333333333333333"),
    signBit8: i8("0x8000000000000000"),
    half: i8("0x80000000"),
    upper: i8("0xffffffffc0000000"),
  };
  const highWord = `(i64x2.shr_u (v128.andnot ${get("x")} ${get("signBit8")}) (i32.const 32))`;
  const biased = `(f64x2.floor ${times(minus(`(v128.or ${highWord} ${get("magic")})`, get("less")), get("third"))})`;
  const [x, t, r] = ["x", "t", "r"].map(get);
  const low = plus(get("p0"), times(r, plus(get("p1"), times(r, get("p2")))));
  const high = times(times(times(r, r), r), plus(get("p3"), times(r, get("p4"))));
  const root = (source) => `${set("x", `(f64x2.promote_low_f32x4 ${source})`)}
      ${set("t", `(v128.or (i64x2.shl ${plus(biased, get("more"))} (i32.const 32)) (v128.and ${x} ${get("signBit8")}))`)}
      ${set("r", times(times(t, t), over(t, x)))}
      ${set("t", times(t, plus(low, high)))}
      ${set("t", `(v128.and (i64x2.add ${t} ${get("half")}) ${get("upper")})`)}
      ${set("r", over(x, times(t, t)))}
      ${set("r", over(minus(r, t), plus(plus(t, t), r)))}
      ${set("t", `(f32x4.demote_f64x2_zero ${plus(t, times(t, r))})`)}`;
  return `(func (export "cbrt_f32") (param $a i32) (param $out i32) (param $n i32)
    ${declare(["v", "x", "t", "r", "low", ...Object.keys(constants)])}
    ${init(constants)}
    ${wholeVectors(`${set("v", `(v128.load ${get("a")})`)}
      ${root(get("v"))}
      ${set("low", t)}
      ${root(`(i8x16.shuffle 8 9 10 11 12 13 14 15 0 1 2 3 4 5 6 7 ${get("v")} ${get("v")})`)}
      ${set("t", `(i8x16.shuffle 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 ${get("low")} ${t})`)}
      ${set("x", `(f32x4.abs ${get("v")})`)}
      (v128.store ${get("out")} (v128.bitselect ${t} ${add(get("v"), get("v"))}
        (v128.and (f32x4.gt ${x} ${f4("0")}) (f32x4.lt ${x} ${f4("inf")}))))
      ${step("a", 16)} ${step("out", 16)}`)}
  )`;
}

/**
 * exp2_f32(a, out, n): 2^x = 2^k * 2^r with k = round(x), so r is exact and powers of two are too.
 * 2^k is applied in two halves, which rounds once when the result is subnormal and overflows to
 * infinity only when the result does. The polynomial is the minimax one of Cephes exp2f.
 */
function exp2F32() {
  const constants = {
    most: f4("160"),
    least: f4("-160"),
    bias: i4(127),
    one: f4("1.0"),
    c1: f4("6.931472028550421e-1"),
    c2: f4("2.402264791363012e-1"),
    c3: f4("5.550332471162809e-2"),
    c4: f4("9.618437357674640e-3"),
    c5: f4("1.339887440266574e-3"),
    c6: f4("1.535336188319500e-4"),
  };
  const pow2 = (k) => `(i32x4.shl (i32x4.add ${k} ${get("bias")}) (i32.const 23))`;
  return `(func (export "exp2_f32") (param $a i32) (param $out i32) (param $n i32)
    ${declare(["x", "k", "r", "half", ...Object.keys(constants)])}
    ${init(constants)}
    ${wholeVectors(`${set("x", `(f32x4.pmax (f32x4.pmin (v128.load ${get("a")}) ${get("most")}) ${get("least")})`)}
      ${set("k", `(f32x4.nearest ${get("x")})`)}
      ${set("r", sub(get("x"), get("k")))}
      ${set("k", `(i32x4.trunc_sat_f32x4_s ${get("k")})`)}
      ${set("half", `(i32x4.shr_s ${get("k")} (i32.const 1))`)}
      (v128.store ${get("out")} ${mul(
        mul(poly("r", ["one", "c1", "c2", "c3", "c4", "c5", "c6"]), pow2(get("half"))),
        pow2(`(i32x4.sub ${get("k")} ${get("half")})`)
      )})
      ${step("a", 16)} ${step("out", 16)}`)}
  )`;
}

/**
 * atan2_f32(y, x, out, n, yStep, xStep): a step is 16, or 0 to use one vector for every element,
 * so atan(y) is atan2(y, 1).
 *
 * With q = 0, 1 or 2, atan(|y| / |x|) = q * pi/4 + atan(t), where t is |y| / |x|, then
 * (|y| - |x|) / (|y| + |x|), then -|x| / |y|, and |t| <= tan(pi/8). For x < 0 the angle is pi
 * minus that. pi/4 is split so that q times its first part is exact. The polynomial is the
 * minimax one of Cephes atanf.
 */
function atan2F32() {
  const constants = {
    signBit: i4("0x80000000"),
    huge: f4("0x1p100"),
    shrink: f4("0x1p-64"),
    grow: f4("0x1p24"),
    tiny: f4("0x1p-149"),
    zero: f4("0"),
    one: f4("1.0"),
    four: f4("4.0"),
    steepFrom: f4("2.414213562373095"),
    flatTo: f4("0.4142135623730950"),
    piHi: f4("0.78515625"),
    piLo: f4("2.4191339744830962e-4"),
    c1: f4("-3.33329491539e-1"),
    c2: f4("1.99777106478e-1"),
    c3: f4("-1.38776856032e-1"),
    c4: f4("8.05374449538e-2"),
  };
  const and = (a, b) => `(v128.and ${a} ${b})`;
  const without = (a, mask) => `(v128.andnot ${a} ${get(mask)})`;
  const abs = (pointer) => `(v128.andnot (v128.load ${get(pointer)}) ${get("signBit")})`;
  return `(func (export "atan2_f32") (param $y i32) (param $x i32) (param $out i32) (param $n i32) (param $yStep i32) (param $xStep i32)
    ${declare(["ay", "ax", "s", "steep", "flat", "t", "t2", "q", ...Object.keys(constants)])}
    ${init(constants)}
    ${wholeVectors(`${set("ay", abs("y"))}
      ${set("ax", abs("x"))}
      ;; Scale the pair, so that |y| + |x| and 2.4 |x| do not overflow and 0.4 |x| is not subnormal.
      ${set("s", `(v128.bitselect ${get("shrink")} ${get("grow")} (f32x4.gt (f32x4.pmax ${get("ay")} ${get("ax")}) ${get("huge")}))`)}
      ${set("ay", mul(get("ay"), get("s")))}
      ${set("ax", mul(get("ax"), get("s")))}
      ${set("steep", `(f32x4.gt ${get("ay")} ${mul(get("ax"), get("steepFrom"))})`)}
      ${set("flat", `(v128.or (f32x4.lt ${get("ay")} ${mul(get("ax"), get("flatTo"))}) (f32x4.eq ${get("ay")} ${get("zero")}))`)}
      ;; Equal magnitudes give t = 0, also when both are infinite. The divisor is 0 only for 0 / 0.
      ${set(
        "t",
        div(
          `(v128.andnot ${sub(without(get("ay"), "steep"), without(get("ax"), "flat"))} (f32x4.eq ${get("ay")} ${get("ax")}))`,
          `(f32x4.pmax ${add(without(get("ay"), "flat"), without(get("ax"), "steep"))} ${get("tiny")})`
        )
      )}
      ${set("q", add(without(get("one"), "flat"), and(get("one"), get("steep"))))}
      ${set("s", `(v128.load ${get("x")})`)}
      ${set("t", `(v128.xor ${get("t")} ${and(get("s"), get("signBit"))})`)}
      ${set("q", `(v128.bitselect ${sub(get("four"), get("q"))} ${get("q")} (i32x4.shr_s ${get("s")} (i32.const 31)))`)}
      ${set("t2", mul(get("t"), get("t")))}
      (v128.store ${get("out")} (v128.or ${and(`(v128.load ${get("y")})`, get("signBit"))} ${add(
        mul(get("q"), get("piHi")),
        add(
          get("t"),
          add(
            mul(mul(get("t"), get("t2")), poly("t2", ["c1", "c2", "c3", "c4"])),
            mul(get("q"), get("piLo"))
          )
        )
      )}))
      ${step("y", "yStep")} ${step("x", "xStep")} ${step("out", 16)}`)}
  )`;
}

/** where_<bits>(cond, x, y, out, n): elements of `bytes` bytes of x where the byte of cond is not 0, else of y. */
function where(bytes) {
  const vec = bytes === 4 ? "i32x4" : "i64x2";
  const wide =
    bytes === 4
      ? `(v128.load8x8_s ${get("cond")})`
      : `(i32x4.extend_low_i16x8_s (i16x8.extend_low_i8x16_s (v128.load32_zero ${get("cond")})))`;
  const half = (part, offset) => `(v128.store offset=${offset} ${get("out")} (v128.bitselect
        (v128.load offset=${offset} ${get("y")}) (v128.load offset=${offset} ${get("x")})
        (${vec}.eq (${vec}.extend_${part}_${bytes === 4 ? "i16x8" : "i32x4"}_s ${get("c")}) ${get("zero")})))`;
  return `(func (export "where_${bytes * 8}") (param $cond i32) (param $x i32) (param $y i32) (param $out i32) (param $n i32)
    ${declare(["c", "zero"])}
    (loop $l
      ${set("c", wide)}
      ${half("low", 0)}
      ${half("high", 16)}
      ${step("cond", 32 / bytes)} ${step("x", 32)} ${step("y", 32)} ${step("out", 32)}
      (br_if $l (i32.gt_s (local.tee $n (i32.sub ${get("n")} ${int(32 / bytes)})) (i32.const 0))))
  )`;
}

/**
 * trapezoids_<type>(y, x, out, n): sums of the first n (a multiple of 4) terms y[i] + y[i + 1], or
 * (x[i + 1] - x[i]) * (y[i] + y[i + 1]) / 2 when x is not 0. Every one of the four lanes keeps the
 * exact rounding error of each of its additions, so `out` receives four sums and four corrections.
 */
function trapezoids(type) {
  const { bytes } = elementType(type);
  const at = (pointer, offset) =>
    type === "f64"
      ? `(v128.load offset=${offset} ${get(pointer)})`
      : `(f64x2.promote_low_f32x4 (v128.load64_zero offset=${offset} ${get(pointer)}))`;
  const op = (name) => (a, b) => `(f64x2.${name} ${a} ${b})`;
  const [plus, minus, times] = ["add", "sub", "mul"].map(op);
  const pair = (i) => {
    const [here, next] = [2 * i * bytes, (2 * i + 1) * bytes];
    return `${set("t", plus(at("y", here), at("y", next)))}
      (if ${get("x")} (then ${set("t", times(times(minus(at("x", next), at("x", here)), get("t")), get("half")))}))
      ${set("s", plus(get(`sum${i}`), get("t")))}
      ${set("b", minus(get("s"), get(`sum${i}`)))}
      ${set(`fix${i}`, plus(get(`fix${i}`), plus(minus(get(`sum${i}`), minus(get("s"), get("b"))), minus(get("t"), get("b")))))}
      ${set(`sum${i}`, get("s"))}`;
  };
  return `(func (export "trapezoids_${type}") (param $y i32) (param $x i32) (param $out i32) (param $n i32)
    ${declare(["t", "s", "b", "half", "sum0", "sum1", "fix0", "fix1"])}
    ${set("half", "(f64x2.splat (f64.const 0.5))")}
    (loop $l
      ${lines(range(2), pair)}
      ${step("y", 4 * bytes)}
      (if ${get("x")} (then ${step("x", 4 * bytes)}))
      (br_if $l (local.tee $n (i32.sub ${get("n")} (i32.const 4)))))
    ${lines(["sum0", "sum1", "fix0", "fix1"], (name, i) => `(v128.store offset=${16 * i} ${get("out")} ${get(name)})`)}
  )`;
}

/**
 * sum_f32(a, n) -> f64, accumulated in f64. Four accumulators, because two leave the loop
 * waiting for the latency of the additions. They start at -0, the identity of IEEE addition, so
 * a sum of negative zeros is -0 as in the scalar code.
 */
function sumF32() {
  const at = (offset) => `offset=${offset} (i32.add ${get("a")} ${get("i")})`;
  const pair = (i) => `(f64x2.promote_low_f32x4 (v128.load64_zero ${at(8 * i)}))`;
  const one = `(f64.promote_f32 (f32.load ${at(0)}))`;
  const plus = (a, b) => `(f64x2.add ${a} ${b})`;
  const loop = (count, body) => `${set("end", mulI(`(i32.and ${get("n")} ${int(-count)})`, int(4)))}
    (block $d (loop $l
      (br_if $d (i32.ge_u ${get("i")} ${get("end")}))
      ${body}
      ${step("i", count * 4)}
      (br $l)))`;
  return `(func (export "sum_f32") (param $a i32) (param $n i32) (result f64)
    ${locals("i32", ["i", "end"])} ${declare(range(4).map((i) => `s${i}`))} ${locals("f64", ["s"])}
    ${lines(range(4), (i) => set(`s${i}`, "(f64x2.splat (f64.const -0))"))}
    ${loop(
      8,
      lines(range(4), (i) => set(`s${i}`, plus(get(`s${i}`), pair(i))))
    )}
    ${set("s0", plus(plus(get("s0"), get("s1")), plus(get("s2"), get("s3"))))}
    ${set("s", `(f64.add (f64x2.extract_lane 0 ${get("s0")}) (f64x2.extract_lane 1 ${get("s0")}))`)}
    ${loop(1, set("s", `(f64.add ${get("s")} ${one})`))}
    ${get("s")}
  )`;
}

/** <name>_<type>(a, n): the extreme of n >= 1 values with four accumulators. */
function extreme(name, type) {
  const { bytes, lanes, shift } = elementType(type);
  const vec = `${type}x${lanes}`;
  const isMax = name.endsWith("max");
  const skipsNaN = name.startsWith("nan");
  const [compare, op] = isMax ? ["lt", "max"] : ["gt", "min"];
  // pmax and pmin keep the first operand when the second is NaN.
  const both = (a, b) => `(${vec}.${skipsNaN ? "p" : ""}${op} ${a} ${b})`;
  const one = (a, b) =>
    skipsNaN ? `(select ${b} ${a} (${type}.${compare} ${a} ${b}))` : `(${type}.${op} ${a} ${b})`;
  const at = (offset) => `(v128.load offset=${offset} (i32.add ${get("a")} ${get("i")}))`;
  const loop = (
    width,
    body
  ) => `${set("end", `(i32.and (i32.shl ${get("n")} ${int(shift)}) ${int(-width)})`)}
    (block $d (loop $l
      (br_if $d (i32.ge_u ${get("i")} ${get("end")}))
      ${body}
      ${step("i", width)}
      (br $l)))`;
  return `(func (export "${name}_${type}") (param $a i32) (param $n i32) (result ${type})
    ${locals("i32", ["i", "end"])} ${declare(range(4).map((i) => `m${i}`))} ${locals(type, ["m", "v"])}
    ${lines(range(4), (i) => set(`m${i}`, `(${vec}.splat (${type}.const ${isMax ? "-inf" : "inf"}))`))}
    ${loop(
      64,
      lines(range(4), (i) => set(`m${i}`, both(get(`m${i}`), at(16 * i))))
    )}
    ${set("m0", both(both(get("m0"), get("m1")), both(get("m2"), get("m3"))))}
    ${loop(16, set("m0", both(get("m0"), at(0))))}
    ${set("m", `(${vec}.extract_lane 0 ${get("m0")})`)}
    ${lines(range(lanes).slice(1), (i) => `${set("v", `(${vec}.extract_lane ${i} ${get("m0")})`)} ${set("m", one(get("m"), get("v")))}`)}
    ${loop(bytes, `${set("v", `(${type}.load (i32.add ${get("a")} ${get("i")}))`)} ${set("m", one(get("m"), get("v")))}`)}
    ${get("m")}
  )`;
}

/**
 * gemm_<type>(a, b, c, m, k, n, aRow, aCol, pack): C[m, n] = A @ B[k, n], where A[i, p] is at the
 * address a + i * aRow + p * aCol, so one kernel serves plain and transposed A. Every result is
 * summed one term at a time in ascending p.
 *
 * Blocks of four rows by two vectors do the work. Where A is contiguous along p or along i, whole
 * vectors of A are loaded and multiplied lane by lane, which saves a splat for every element. A
 * last block that would stick out is moved back inside, so it computes some results again. Rows
 * shorter than a vector are computed with whole vectors all the same: what is stored past the end
 * of a row is overwritten by the next rows, so C and B need 32 bytes of slack after them.
 * One or two rows that remain are computed one at a time, as sums of scaled rows of B. When
 * `pack` is not 0, each strip of B is first copied there, which keeps large products inside the
 * caches.
 */
function gemmRows(type) {
  const t = elementType(type);
  const rows = range(4);
  const cols = [0, 1];
  const at = (base) => addI(get(base), get("offset"));
  const loadB = (
    columns = cols
  ) => `${lines(columns, (c) => set(`y${c}`, `(v128.load offset=${c * 16} ${get("bp")})`))}
    ${step("bp", "bStep")}`;
  const accumulate = (r, x, columns = cols) =>
    `${set("z", x)} ${lines(columns, (c) => t.madd(`s${r}${c}`, get(`y${c}`), get("z")))}`;
  // One p at a time, for any layout of A.
  const eachP = (columns) =>
    whileAtLeast(
      "p",
      1,
      `${loadB(columns)}
      ${lines(rows, (r) => accumulate(r, `(${t.splat} ${at(`a${r}`)})`, columns))}
      ${step("offset", "aCol")} ${step("p", -1)}`
    );
  // A is contiguous along p: the lanes of a load are consecutive values of p.
  const alongP = (columns) =>
    whileAtLeast(
      "p",
      t.lanes,
      `${lines(rows, (r) => set(`x${r}`, `(v128.load ${at(`a${r}`)})`))}
      ${lines(range(t.lanes), (l) => `${loadB(columns)} ${lines(rows, (r) => accumulate(r, t.lane(`x${r}`, l), columns))}`)}
      ${step("offset", 16)} ${step("p", -t.lanes)}`
    );
  // A is contiguous along i: the lanes of a load are consecutive rows.
  const alongRows = (columns) =>
    whileAtLeast(
      "p",
      1,
      `${loadB(columns)}
      ${lines(range(4 / t.lanes), (v) => set(`x${v}`, `(v128.load offset=${v * 16} ${at("a0")})`))}
      ${lines(rows, (r) => accumulate(r, t.lane(`x${Math.floor(r / t.lanes)}`, r % t.lanes), columns))}
      ${step("offset", "aCol")} ${step("p", -1)}`
    );
  /** All terms of a block, whatever the layout of A. */
  const products = (columns) => `(if (i32.eq ${get("aRow")} ${int(t.bytes)})
      (then ${alongRows(columns)})
      (else (if (i32.eq ${get("aCol")} ${int(t.bytes)}) (then ${alongP(columns)}))))
    ${eachP(columns)}`;
  /** One block with `cols` vectors per row, from the start to the stored results. */
  const wholeBlock = (
    columns
  ) => `${lines(rows, (r) => lines(columns, (c) => set(`s${r}${c}`, "(v128.const i64x2 0 0)")))}
    ${products(columns)}
    ${set("cp", addI(get("ci"), get("start")))}
    ${lines(rows, (r) => `${lines(columns, (c) => `(v128.store offset=${c * 16} ${get("cp")} ${get(`s${r}${c}`)})`)} ${step("cp", "cRow")}`)}`;
  const inBlocks = `(i32.lt_s ${get("i")} ${get("whole")})`;
  /** C[0] += x0 * B[0] + ..., term by term, for `count` rows of B at a time. */
  const addScaledRows = (count) => {
    const terms = range(count);
    return whileAtLeast(
      "p",
      count,
      `${lines(
        terms,
        (q) => `${set(`x${q}`, `(${t.splat} ${at("a")})`)} ${step("offset", "aCol")}
      ${set(`a${q}`, get("bp"))} ${step("bp", "cRow")}`
      )}
      ${set("j", int(0))}
      (loop $vectors
        ${set("z", `(v128.load ${addI(get("c"), get("j"))})`)}
        ${lines(terms, (q) => t.madd("z", get(`x${q}`), `(v128.load ${addI(get(`a${q}`), get("j"))})`))}
        (v128.store ${addI(get("c"), get("j"))} ${get("z")})
        ${step("j", 16)}
        (br_if $vectors (i32.lt_s ${get("j")} ${get("cRow")})))
      ${step("p", -count)}`
    );
  };
  /** Four rows for a product of only `count` terms, a vector at a time over the whole row. */
  const fewTerms = (count) => {
    const terms = range(count);
    return `(if (i32.eq ${get("k")} ${int(count)})
      (then
        (loop $rows
          (if (i32.gt_s ${addI(get("i"), int(4))} ${get("m")}) (then ${set("i", `(i32.sub ${get("m")} ${int(4)})`)}))
          ${set("a0", addI(get("a"), mulI(get("i"), get("aRow"))))}
          ${lines(rows, (r) => `${lines(terms, (q) => set(`s${r}${q}`, `(${t.splat} ${atTerm("a0", "aCol", q)})`))} ${step("a0", "aRow")}`)}
          ${set("a0", addI(get("c"), mulI(get("i"), get("cRow"))))}
          ${lines([1, 2, 3], (r) => set(`a${r}`, addI(get(`a${r - 1}`), get("cRow"))))}
          ${set("j", int(0))}
          (loop $vectors
            (if (i32.and (i32.gt_s ${addI(get("j"), int(16))} ${get("cRow")}) (i32.ne ${get("j")} ${int(0)}))
              (then ${set("j", `(i32.sub ${get("cRow")} ${int(16)})`)}))
            ${lines(terms, (q) => set(`y${q}`, `(v128.load ${addI(atTerm("b", "cRow", q), get("j"))})`))}
            ${lines(rows, (r) => `${set("z", "(v128.const i64x2 0 0)")} ${lines(terms, (q) => t.madd("z", get(`s${r}${q}`), get(`y${q}`)))} (v128.store ${at2(`a${r}`)} ${get("z")})`)}
            ${step("j", 16)}
            (br_if $vectors (i32.lt_s ${get("j")} ${get("cRow")})))
          ${step("i", 4)}
          (br_if $rows ${inBlocks}))
        (br $blocksDone)))`;
  };
  const at2 = (base) => addI(get(base), get("j"));
  const atTerm = (base, by, q) => (q === 0 ? get(base) : addI(atTerm(base, by, q - 1), get(by)));
  return `(func (export "gemm_${type}") (param $a i32) (param $b i32) (param $c i32) (param $m i32) (param $k i32) (param $n i32) (param $aRow i32) (param $aCol i32) (param $pack i32)
    ${locals("i32", ["i", "j", "p", "offset", "a0", "a1", "a2", "a3", "bp", "bStep", "ci", "cp", "cRow", "start", "whole", "left", "width"])}
    ${locals("v128", ["x0", "x1", "x2", "x3", "y0", "y1", "z", ...rows.flatMap((r) => [0, 1, 2].map((c) => `s${r}${c}`)), "y2"])}
    ${set("cRow", `(i32.shl ${get("n")} ${int(t.shift)})`)}
    ;; Rows computed in blocks of four: all but one or two that remain
    ${set("whole", `(i32.and ${get("m")} ${int(-4)})`)}
    (if (i32.and (i32.gt_s ${get("m")} ${int(3)}) (i32.eq (i32.and ${get("m")} ${int(3)}) ${int(3)}))
      (then ${set("whole", get("m"))}))
    (block $blocksDone
    (br_if $blocksDone (i32.eqz ${get("whole")}))
    ${lines([1, 2, 3], fewTerms)}
    ${set("bStep", `(select ${int(32)} ${get("cRow")} ${get("pack")})`)}
    (loop $blocks
      ;; Four rows. With packing, all rows of a strip come before the next strip.
      (if (i32.or (i32.eqz ${get("j")}) (i32.ne ${get("pack")} ${int(0)}))
        (then
          (if (i32.gt_s ${addI(get("i"), int(4))} ${get("m")}) (then ${set("i", `(i32.sub ${get("m")} ${int(4)})`)}))
          ${set("a0", addI(get("a"), mulI(get("i"), get("aRow"))))}
          ${lines([1, 2, 3], (r) => set(`a${r}`, addI(get(`a${r - 1}`), get("aRow"))))}
          ${set("ci", addI(get("c"), mulI(get("i"), get("cRow"))))}))
      ;; Two vectors, or one if that is enough, moved back when they stick out of a longer row.
      ${set("start", get("j"))}
      ${set("left", `(i32.sub ${get("cRow")} ${get("j")})`)}
      ${set("width", `(select ${int(32)} ${int(16)} (i32.gt_s ${get("left")} ${int(16)}))`)}
      (if (i32.and (i32.lt_s ${get("left")} ${get("width")}) (i32.ge_s ${get("cRow")} ${get("width")}))
        (then ${set("start", `(i32.sub ${get("cRow")} ${get("width")})`)}))
      ${set("bp", addI(get("b"), get("start")))}
      (if ${get("pack")}
        (then
          (if (i32.eqz ${get("i")})
            (then
              ${set("cp", get("pack"))} ${set("p", get("k"))}
              (loop $copy
                ${lines(cols, (c) => `(v128.store offset=${c * 16} ${get("cp")} (v128.load offset=${c * 16} ${get("bp")}))`)}
                ${step("cp", 32)} ${step("bp", "cRow")}
                (br_if $copy (local.tee $p ${addI(get("p"), int(-1))})))))
          ${set("bp", get("pack"))}))
      ${set("offset", int(0))}
      ${set("p", get("k"))}
      (if (i32.eq ${get("width")} ${int(16)})
        (then ${wholeBlock([0])})
        (else ${wholeBlock(cols)}))
      (if ${get("pack")}
        (then
          ${step("i", 4)}
          (br_if $blocks ${inBlocks})
          ${set("i", int(0))}
          ${step("j", 32)}
          (br_if $blocks (i32.lt_s ${get("j")} ${get("cRow")})))
        (else
          ${step("j", 32)}
          (br_if $blocks (i32.lt_s ${get("j")} ${get("cRow")}))
          ${set("j", int(0))}
          ${step("i", 4)}
          (br_if $blocks ${inBlocks})))))
    ;; The other rows, one at a time
    ${set("m", `(i32.sub ${get("m")} ${get("whole")})`)}
    ${set("a", addI(get("a"), mulI(get("whole"), get("aRow"))))}
    ${set("c", addI(get("c"), mulI(get("whole"), get("cRow"))))}
    ${whileAtLeast(
      "m",
      1,
      `${set("j", int(0))}
        (loop $clear
          (v128.store ${addI(get("c"), get("j"))} (v128.const i64x2 0 0))
          ${step("j", 16)}
          (br_if $clear (i32.lt_s ${get("j")} ${get("cRow")})))
        ${set("offset", int(0))} ${set("bp", get("b"))} ${set("p", get("k"))}
        ${addScaledRows(4)}
        ${addScaledRows(1)}
        ${step("a", "aRow")} ${step("c", "cRow")} ${step("m", -1)}`
    )}
  )`;
}

/**
 * gemm_<type>_nt(a, b, c, m, k, n): C[m, n] = A[m, k] @ B[n, k]^T, with both matrices contiguous
 * along k. The products of each lane are summed on their own, then the lanes, then the last
 * k % lanes products one by one. Blocks are four rows of A by `width` rows of B.
 */
function gemmByTranspose(type, width) {
  const t = elementType(type);
  /** The products of some rows of A and some rows of B, in vectors of t.lanes results. */
  const block = (rows, cols) => {
    const cells = rows.flatMap((r) =>
      cols.map((c) => ({ sum: `s${r}${c}`, a: `a${r}`, b: `b${c}`, r, c }))
    );
    const alone = cells.length === 1;
    const vectors = range(alone ? 1 : cells.length / t.lanes).map((v) =>
      range(t.lanes).map((l) => cells[alone ? 0 : v * t.lanes + l])
    );
    const at = (base) => addI(get(base), get("p"));
    /** One element from each address. */
    const gather = (bases) =>
      bases.every((base) => base === bases[0])
        ? `(${t.splat} ${at(bases[0])})`
        : bases.reduce(
            (vector, base, l) =>
              l === 0 ? `(${t.loadOne} ${at(base)})` : `(${t.loadLane} ${l} ${at(base)} ${vector})`,
            ""
          );
    const target = (cell) => `offset=${cell.c * t.bytes}`;
    const address = (cell) => addI(get(`c${cell.r}`), get("j"));
    const store = (vector, name) =>
      !alone && vector[0].r === vector[1].r
        ? `(v128.store ${target(vector[0])} ${address(vector[0])} ${get(name)})`
        : lines(
            alone ? [vector[0]] : vector,
            (cell, l) => `(${t.storeLane} ${target(cell)} ${l} ${address(cell)} ${get(name)})`
          );
    return `${lines(cells, (cell) => set(cell.sum, "(v128.const i64x2 0 0)"))}
      ${set("p", int(0))}
      (block $done (loop $lanes
        (br_if $done (i32.ge_s ${get("p")} ${get("whole")}))
        ${lines(cols, (c) => set(`y${c}`, `(v128.load ${at(`b${c}`)})`))}
        ${lines(rows, (r) => `${set("x", `(v128.load ${at(`a${r}`)})`)} ${lines(cols, (c) => t.madd(`s${r}${c}`, get("x"), get(`y${c}`)))}`)}
        ${step("p", 16)} (br $lanes)))
      ${lines(vectors, (vector, v) =>
        t.laneSums(
          vector.map((cell) => cell.sum),
          `t${v}`
        )
      )}
      (block $done (loop $ones
        (br_if $done (i32.ge_s ${get("p")} ${get("row")}))
        ${lines(vectors, (vector, v) => t.madd(`t${v}`, gather(vector.map((cell) => cell.a)), gather(vector.map((cell) => cell.b))))}
        ${step("p", t.bytes)} (br $ones)))
      ${lines(vectors, (vector, v) => store(vector, `t${v}`))}`;
  };
  const rows = range(4);
  const wide = range(width);
  const colsLoop = (rowSet, cols) => `(block $done (loop $cols
        (br_if $done (i32.gt_s ${addI(get("j"), int(cols.length * t.bytes))} ${get("cRow")}))
        ${lines(cols, (c) => set(`b${c}`, c === 0 ? addI(get("b"), mulI(get("j"), get("k"))) : addI(get(`b${c - 1}`), get("row"))))}
        ${block(rowSet, cols)}
        ${step("j", cols.length * t.bytes)} (br $cols)))`;
  /** The row r of a block, or the last row of A for a block that sticks out. */
  const pointers = lines(rows, (r) => {
    const index = `(select ${addI(get("i"), int(r))} ${get("last")} (i32.lt_s ${addI(get("i"), int(r))} ${get("last")}))`;
    return `${set("p", index)} ${set(`a${r}`, addI(get("a"), mulI(get("p"), get("row"))))} ${set(`c${r}`, addI(get("c"), mulI(get("p"), get("cRow"))))}`;
  });
  // At most two rows left: half a block. The float32 blocks are too wide for that to pay off.
  const tailRows = (whole) =>
    type === "f32"
      ? whole
      : `(if (i32.ge_s ${addI(get("i"), int(2))} ${get("m")})
        (then ${colsLoop([0, 1], wide)} ${colsLoop([0, 1], [0])})
        (else ${whole}))`;
  return `(func (export "gemm_${type}_nt") (param $a i32) (param $b i32) (param $c i32) (param $m i32) (param $k i32) (param $n i32)
    ${locals("i32", ["i", "j", "p", "row", "whole", "cRow", "last", ...wide.map((c) => `b${c}`), ...rows.flatMap((r) => [`a${r}`, `c${r}`])])}
    ${locals("v128", ["x", "t0", "t1", "t2", "t3", ...wide.map((c) => `y${c}`), ...rows.flatMap((r) => wide.map((c) => `s${r}${c}`))])}
    ${set("row", `(i32.shl ${get("k")} ${int(t.shift)})`)}
    ${set("whole", `(i32.and ${get("row")} ${int(-16)})`)}
    ${set("cRow", `(i32.shl ${get("n")} ${int(t.shift)})`)}
    ${set("last", `(i32.sub ${get("m")} ${int(1)})`)}
    (if (i32.eqz ${get("last")})
      (then
        ${set("a0", get("a"))} ${set("c0", get("c"))}
        ${colsLoop([0], [0])}
        (return)))
    (loop $blocks
      ${pointers}
      ${set("j", int(0))}
      ${tailRows(`${colsLoop(rows, wide)}
      ${colsLoop(rows, [0])}`)}
      ${step("i", 4)}
      (br_if $blocks (i32.lt_s ${get("i")} ${get("m")})))
  )`;
}

/** Two distances of product_to_euclidean_f64, in the local square; keep is set where they are kept. */
const distanceFromProduct = (
  load
) => `(local.set $scale (f64x2.add (local.get $x) (${load} (i32.add (local.get $yNorms) (local.get $j)))))
            (local.set $square (${load} (i32.add (local.get $c) (local.get $j))))
            (local.set $square (f64x2.sub (local.get $scale) (f64x2.add (local.get $square) (local.get $square))))
            (local.set $keep (f64x2.gt (local.get $square) (f64x2.mul (local.get $limit) (local.get $scale))))
            (local.set $square (v128.bitselect (f64x2.sqrt (local.get $square)) (local.get $nan) (local.get $keep)))`;

const absAtMost = (x, limit) => `(f32x4.le (f32x4.abs ${get(x)}) ${get(limit)})`;
const LIMIT_87 = { limit: f4("87.0") };

const WAT = `(module
  (memory (export "memory") 16 16384)

  ;; ════════════════════════════════════════════════════════════════════════
  ;; 1. GEMM KERNELS (f32 and f64, NN / NT / TN, exact tails)
  ;; ════════════════════════════════════════════════════════════════════════

  ${gemmRows("f32")}
  ${gemmByTranspose("f32", 4)}
  ${gemmRows("f64")}
  ${gemmByTranspose("f64", 2)}

  ;; ════════════════════════════════════════════════════════════════════════
  ;; 2. LINEAR ALGEBRA KERNELS (LU, LU-Solve, Cholesky, Tridiagonalization)
  ;; ════════════════════════════════════════════════════════════════════════

  ;; lu_factor_f64: in-place square LU with partial pivoting (f64x2 SIMD row elimination)
  ;; Returns: +1 or -1 (permutation sign), or 0 if singular (exact zero pivot).
  (func (export "lu_factor_f64") (param $a i32) (param $piv i32) (param $n i32) (result i32)
    (local $i i32) (local $j i32) (local $col i32) (local $maxRow i32)
    (local $rowBytes i32) (local $cRow i32) (local $mRow i32) (local $iRow i32)
    (local $maxVal f64) (local $v f64) (local $pivot f64) (local $factor f64)
    (local $fv v128) (local $tmp f64) (local $tp i32) (local $sign i32)
    (local $jEnd i32) (local $jEnd4 i32)

    (local.set $sign (i32.const 1))
    (local.set $rowBytes (i32.shl (local.get $n) (i32.const 3)))
    (local.set $i (i32.const 0))
    (block $init_d
      (loop $init_l
        (br_if $init_d (i32.ge_u (local.get $i) (local.get $n)))
        (i32.store (i32.add (local.get $piv) (i32.shl (local.get $i) (i32.const 2))) (local.get $i))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $init_l)
      )
    )

    (local.set $col (i32.const 0))
    (block $col_d
      (loop $col_l
        (br_if $col_d (i32.ge_u (local.get $col) (local.get $n)))
        (local.set $cRow (i32.add (local.get $a) (i32.mul (local.get $col) (local.get $rowBytes))))
        (local.set $maxRow (local.get $col))
        (local.set $maxVal (f64.abs (f64.load (i32.add (local.get $cRow) (i32.shl (local.get $col) (i32.const 3))))))
        (local.set $i (i32.add (local.get $col) (i32.const 1)))
        (block $piv_d
          (loop $piv_l
            (br_if $piv_d (i32.ge_u (local.get $i) (local.get $n)))
            (local.set $v (f64.abs (f64.load (i32.add (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $rowBytes))) (i32.shl (local.get $col) (i32.const 3))))))
            (if (f64.gt (local.get $v) (local.get $maxVal))
              (then
                (local.set $maxVal (local.get $v))
                (local.set $maxRow (local.get $i))
              )
            )
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $piv_l)
          )
        )
        (if (f64.eq (local.get $maxVal) (f64.const 0))
          (then (return (i32.const 0)))
        )
        (if (i32.ne (local.get $maxRow) (local.get $col))
          (then
            (local.set $mRow (i32.add (local.get $a) (i32.mul (local.get $maxRow) (local.get $rowBytes))))
            (local.set $j (i32.const 0))
            (block $sw_d
              (loop $sw_l
                (br_if $sw_d (i32.ge_u (local.get $j) (local.get $rowBytes)))
                (local.set $tmp (f64.load (i32.add (local.get $cRow) (local.get $j))))
                (f64.store (i32.add (local.get $cRow) (local.get $j)) (f64.load (i32.add (local.get $mRow) (local.get $j))))
                (f64.store (i32.add (local.get $mRow) (local.get $j)) (local.get $tmp))
                (local.set $j (i32.add (local.get $j) (i32.const 8)))
                (br $sw_l)
              )
            )
            (local.set $tp (i32.load (i32.add (local.get $piv) (i32.shl (local.get $col) (i32.const 2)))))
            (i32.store (i32.add (local.get $piv) (i32.shl (local.get $col) (i32.const 2))) (i32.load (i32.add (local.get $piv) (i32.shl (local.get $maxRow) (i32.const 2)))))
            (i32.store (i32.add (local.get $piv) (i32.shl (local.get $maxRow) (i32.const 2))) (local.get $tp))
            (local.set $sign (i32.sub (i32.const 0) (local.get $sign)))
          )
        )
        (local.set $pivot (f64.load (i32.add (local.get $cRow) (i32.shl (local.get $col) (i32.const 3)))))
        (local.set $i (i32.add (local.get $col) (i32.const 1)))
        (block $el_d
          (loop $el_l
            (br_if $el_d (i32.ge_u (local.get $i) (local.get $n)))
            (local.set $iRow (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $rowBytes))))
            (local.set $factor (f64.div (f64.load (i32.add (local.get $iRow) (i32.shl (local.get $col) (i32.const 3)))) (local.get $pivot)))
            (f64.store (i32.add (local.get $iRow) (i32.shl (local.get $col) (i32.const 3))) (local.get $factor))
            (if (f64.ne (local.get $factor) (f64.const 0))
              (then
                (local.set $fv (f64x2.splat (local.get $factor)))
                (local.set $j (i32.shl (i32.add (local.get $col) (i32.const 1)) (i32.const 3)))
                (local.set $jEnd4 (i32.sub (local.get $rowBytes) (i32.const 64)))
                (if (i32.ge_s (local.get $jEnd4) (i32.const 0))
                  (then
                    (block $e4d
                      (loop $e4l
                        (br_if $e4d (i32.gt_s (local.get $j) (local.get $jEnd4)))
                        (v128.store (i32.add (local.get $iRow) (local.get $j))
                          (f64x2.sub (v128.load (i32.add (local.get $iRow) (local.get $j))) (f64x2.mul (local.get $fv) (v128.load (i32.add (local.get $cRow) (local.get $j))))))
                        (v128.store offset=16 (i32.add (local.get $iRow) (local.get $j))
                          (f64x2.sub (v128.load offset=16 (i32.add (local.get $iRow) (local.get $j))) (f64x2.mul (local.get $fv) (v128.load offset=16 (i32.add (local.get $cRow) (local.get $j))))))
                        (v128.store offset=32 (i32.add (local.get $iRow) (local.get $j))
                          (f64x2.sub (v128.load offset=32 (i32.add (local.get $iRow) (local.get $j))) (f64x2.mul (local.get $fv) (v128.load offset=32 (i32.add (local.get $cRow) (local.get $j))))))
                        (v128.store offset=48 (i32.add (local.get $iRow) (local.get $j))
                          (f64x2.sub (v128.load offset=48 (i32.add (local.get $iRow) (local.get $j))) (f64x2.mul (local.get $fv) (v128.load offset=48 (i32.add (local.get $cRow) (local.get $j))))))
                        (local.set $j (i32.add (local.get $j) (i32.const 64)))
                        (br $e4l)
                      )
                    )
                  )
                )
                (local.set $jEnd (i32.sub (local.get $rowBytes) (i32.const 16)))
                (if (i32.ge_s (local.get $jEnd) (i32.const 0))
                  (then
                    (block $e2d
                      (loop $e2l
                        (br_if $e2d (i32.gt_s (local.get $j) (local.get $jEnd)))
                        (v128.store (i32.add (local.get $iRow) (local.get $j))
                          (f64x2.sub (v128.load (i32.add (local.get $iRow) (local.get $j))) (f64x2.mul (local.get $fv) (v128.load (i32.add (local.get $cRow) (local.get $j))))))
                        (local.set $j (i32.add (local.get $j) (i32.const 16)))
                        (br $e2l)
                      )
                    )
                  )
                )
                (block $e1d
                  (loop $e1l
                    (br_if $e1d (i32.ge_u (local.get $j) (local.get $rowBytes)))
                    (f64.store (i32.add (local.get $iRow) (local.get $j))
                      (f64.sub (f64.load (i32.add (local.get $iRow) (local.get $j))) (f64.mul (local.get $factor) (f64.load (i32.add (local.get $cRow) (local.get $j))))))
                    (local.set $j (i32.add (local.get $j) (i32.const 8)))
                    (br $e1l)
                  )
                )
              )
            )
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $el_l)
          )
        )
        (local.set $col (i32.add (local.get $col) (i32.const 1)))
        (br $col_l)
      )
    )
    (local.get $sign)
  )

  ;; lu_solve_f64: solve LU @ X = P @ B into X (n x nrhs) using f64x2 SIMD along nrhs!
  (func (export "lu_solve_f64") (param $lu i32) (param $piv i32) (param $b i32) (param $x i32) (param $n i32) (param $nrhs i32)
    (local $i i32) (local $k i32) (local $c i32)
    (local $nRow i32) (local $bRow i32) (local $bRow2 i32)
    (local $src i32) (local $dst i32) (local $iRow i32) (local $kRow i32)
    (local $f f64) (local $fv v128) (local $invDiag f64) (local $invV v128)

    (local.set $nRow (i32.shl (local.get $n) (i32.const 3)))
    (local.set $bRow (i32.shl (local.get $nrhs) (i32.const 3)))
    (local.set $bRow2 (i32.shl (i32.and (local.get $nrhs) (i32.const -2)) (i32.const 3)))

    ;; Permute rows: X[i, :] = B[piv[i], :]
    (local.set $i (i32.const 0))
    (block $pm_d
      (loop $pm_l
        (br_if $pm_d (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $src (i32.add (local.get $b) (i32.mul (i32.load (i32.add (local.get $piv) (i32.shl (local.get $i) (i32.const 2)))) (local.get $bRow))))
        (local.set $dst (i32.add (local.get $x) (i32.mul (local.get $i) (local.get $bRow))))
        (local.set $c (i32.const 0))
        (block $cp_d
          (loop $cp_l
            (br_if $cp_d (i32.ge_u (local.get $c) (local.get $bRow)))
            (f64.store (i32.add (local.get $dst) (local.get $c)) (f64.load (i32.add (local.get $src) (local.get $c))))
            (local.set $c (i32.add (local.get $c) (i32.const 8)))
            (br $cp_l)
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $pm_l)
      )
    )

    ;; Forward substitution: L Y = P B (unit diagonal)
    (local.set $i (i32.const 1))
    (block $fw_d
      (loop $fw_l
        (br_if $fw_d (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $iRow (i32.add (local.get $lu) (i32.mul (local.get $i) (local.get $nRow))))
        (local.set $dst (i32.add (local.get $x) (i32.mul (local.get $i) (local.get $bRow))))
        (local.set $k (i32.const 0))
        (block $fk_d
          (loop $fk_l
            (br_if $fk_d (i32.ge_u (local.get $k) (local.get $i)))
            (local.set $f (f64.load (i32.add (local.get $iRow) (i32.shl (local.get $k) (i32.const 3)))))
            (if (f64.ne (local.get $f) (f64.const 0))
              (then
                (local.set $fv (f64x2.splat (local.get $f)))
                (local.set $kRow (i32.add (local.get $x) (i32.mul (local.get $k) (local.get $bRow))))
                (local.set $c (i32.const 0))
                (block $fc2_d
                  (loop $fc2_l
                    (br_if $fc2_d (i32.ge_u (local.get $c) (local.get $bRow2)))
                    (v128.store (i32.add (local.get $dst) (local.get $c))
                      (f64x2.sub (v128.load (i32.add (local.get $dst) (local.get $c))) (f64x2.mul (local.get $fv) (v128.load (i32.add (local.get $kRow) (local.get $c))))))
                    (local.set $c (i32.add (local.get $c) (i32.const 16)))
                    (br $fc2_l)
                  )
                )
                (if (i32.lt_u (local.get $c) (local.get $bRow))
                  (then
                    (f64.store (i32.add (local.get $dst) (local.get $c))
                      (f64.sub (f64.load (i32.add (local.get $dst) (local.get $c))) (f64.mul (local.get $f) (f64.load (i32.add (local.get $kRow) (local.get $c))))))
                  )
                )
              )
            )
            (local.set $k (i32.add (local.get $k) (i32.const 1)))
            (br $fk_l)
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $fw_l)
      )
    )

    ;; Back substitution: U X = Y
    (local.set $i (i32.sub (local.get $n) (i32.const 1)))
    (block $bw_d
      (loop $bw_l
        (br_if $bw_d (i32.lt_s (local.get $i) (i32.const 0)))
        (local.set $iRow (i32.add (local.get $lu) (i32.mul (local.get $i) (local.get $nRow))))
        (local.set $dst (i32.add (local.get $x) (i32.mul (local.get $i) (local.get $bRow))))
        (local.set $k (i32.add (local.get $i) (i32.const 1)))
        (block $bk_d
          (loop $bk_l
            (br_if $bk_d (i32.ge_u (local.get $k) (local.get $n)))
            (local.set $f (f64.load (i32.add (local.get $iRow) (i32.shl (local.get $k) (i32.const 3)))))
            (if (f64.ne (local.get $f) (f64.const 0))
              (then
                (local.set $fv (f64x2.splat (local.get $f)))
                (local.set $kRow (i32.add (local.get $x) (i32.mul (local.get $k) (local.get $bRow))))
                (local.set $c (i32.const 0))
                (block $bc2_d
                  (loop $bc2_l
                    (br_if $bc2_d (i32.ge_u (local.get $c) (local.get $bRow2)))
                    (v128.store (i32.add (local.get $dst) (local.get $c))
                      (f64x2.sub (v128.load (i32.add (local.get $dst) (local.get $c))) (f64x2.mul (local.get $fv) (v128.load (i32.add (local.get $kRow) (local.get $c))))))
                    (local.set $c (i32.add (local.get $c) (i32.const 16)))
                    (br $bc2_l)
                  )
                )
                (if (i32.lt_u (local.get $c) (local.get $bRow))
                  (then
                    (f64.store (i32.add (local.get $dst) (local.get $c))
                      (f64.sub (f64.load (i32.add (local.get $dst) (local.get $c))) (f64.mul (local.get $f) (f64.load (i32.add (local.get $kRow) (local.get $c))))))
                  )
                )
              )
            )
            (local.set $k (i32.add (local.get $k) (i32.const 1)))
            (br $bk_l)
          )
        )
        (local.set $invDiag (f64.load (i32.add (local.get $iRow) (i32.shl (local.get $i) (i32.const 3)))))
        (local.set $invV (f64x2.splat (local.get $invDiag)))
        (local.set $c (i32.const 0))
        (block $dv2_d
          (loop $dv2_l
            (br_if $dv2_d (i32.ge_u (local.get $c) (local.get $bRow2)))
            (v128.store (i32.add (local.get $dst) (local.get $c))
              (f64x2.div (v128.load (i32.add (local.get $dst) (local.get $c))) (local.get $invV)))
            (local.set $c (i32.add (local.get $c) (i32.const 16)))
            (br $dv2_l)
          )
        )
        (if (i32.lt_u (local.get $c) (local.get $bRow))
          (then
            (f64.store (i32.add (local.get $dst) (local.get $c))
              (f64.div (f64.load (i32.add (local.get $dst) (local.get $c))) (local.get $invDiag)))
          )
        )
        (local.set $i (i32.sub (local.get $i) (i32.const 1)))
        (br $bw_l)
      )
    )
  )

  ;; cholesky_f64: compute lower triangular L from A (n x n), f64x2 SIMD dots.
  ;; Returns -1 on success, or the 0-based failing row i if not positive definite.
  (func (export "cholesky_f64") (param $a i32) (param $l i32) (param $n i32) (result i32)
    (local $i i32) (local $j i32) (local $k i32) (local $kEnd i32) (local $kEnd2 i32)
    (local $rowBytes i32) (local $iRow i32) (local $jRow i32)
    (local $acc v128) (local $sum f64) (local $val f64) (local $lv v128)

    (local.set $rowBytes (i32.shl (local.get $n) (i32.const 3)))
    (local.set $i (i32.const 0))
    (block $id
      (loop $il
        (br_if $id (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $iRow (i32.add (local.get $l) (i32.mul (local.get $i) (local.get $rowBytes))))
        (local.set $j (i32.const 0))
        (block $jd
          (loop $jl
            (br_if $jd (i32.ge_u (local.get $j) (local.get $i)))
            (local.set $jRow (i32.add (local.get $l) (i32.mul (local.get $j) (local.get $rowBytes))))
            (local.set $kEnd (i32.shl (local.get $j) (i32.const 3)))
            (local.set $kEnd2 (i32.shl (i32.and (local.get $j) (i32.const -2)) (i32.const 3)))
            (local.set $acc (f64x2.splat (f64.const 0)))
            (local.set $k (i32.const 0))
            (block $kd
              (loop $kl
                (br_if $kd (i32.ge_u (local.get $k) (local.get $kEnd2)))
                (local.set $acc (f64x2.add (local.get $acc) (f64x2.mul (v128.load (i32.add (local.get $iRow) (local.get $k))) (v128.load (i32.add (local.get $jRow) (local.get $k))))))
                (local.set $k (i32.add (local.get $k) (i32.const 16)))
                (br $kl)
              )
            )
            (local.set $sum (f64.add (f64x2.extract_lane 0 (local.get $acc)) (f64x2.extract_lane 1 (local.get $acc))))
            (if (i32.lt_u (local.get $k) (local.get $kEnd))
              (then
                (local.set $sum (f64.add (local.get $sum) (f64.mul (f64.load (i32.add (local.get $iRow) (local.get $k))) (f64.load (i32.add (local.get $jRow) (local.get $k))))))
              )
            )
            (f64.store (i32.add (local.get $iRow) (local.get $kEnd))
              (f64.div (f64.sub (f64.load (i32.add (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $rowBytes))) (local.get $kEnd))) (local.get $sum))
                       (f64.load (i32.add (local.get $jRow) (local.get $kEnd)))))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br $jl)
          )
        )
        ;; Diagonal entry
        (local.set $kEnd (i32.shl (local.get $i) (i32.const 3)))
        (local.set $kEnd2 (i32.shl (i32.and (local.get $i) (i32.const -2)) (i32.const 3)))
        (local.set $acc (f64x2.splat (f64.const 0)))
        (local.set $k (i32.const 0))
        (block $dd
          (loop $dl
            (br_if $dd (i32.ge_u (local.get $k) (local.get $kEnd2)))
            (local.set $lv (v128.load (i32.add (local.get $iRow) (local.get $k))))
            (local.set $acc (f64x2.add (local.get $acc) (f64x2.mul (local.get $lv) (local.get $lv))))
            (local.set $k (i32.add (local.get $k) (i32.const 16)))
            (br $dl)
          )
        )
        (local.set $sum (f64.add (f64x2.extract_lane 0 (local.get $acc)) (f64x2.extract_lane 1 (local.get $acc))))
        (if (i32.lt_u (local.get $k) (local.get $kEnd))
          (then
            (local.set $val (f64.load (i32.add (local.get $iRow) (local.get $k))))
            (local.set $sum (f64.add (local.get $sum) (f64.mul (local.get $val) (local.get $val))))
          )
        )
        (local.set $val (f64.sub (f64.load (i32.add (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $rowBytes))) (local.get $kEnd))) (local.get $sum)))
        (if (i32.eqz (f64.gt (local.get $val) (f64.const 0)))
          (then (return (local.get $i)))
        )
        (f64.store (i32.add (local.get $iRow) (local.get $kEnd)) (f64.sqrt (local.get $val)))
        ;; Zero upper triangle of row i
        (local.set $k (i32.add (local.get $kEnd) (i32.const 8)))
        (block $zd
          (loop $zl
            (br_if $zd (i32.ge_u (local.get $k) (local.get $rowBytes)))
            (f64.store (i32.add (local.get $iRow) (local.get $k)) (f64.const 0))
            (local.set $k (i32.add (local.get $k) (i32.const 8)))
            (br $zl)
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $il)
      )
    )
    (i32.const -1)
  )

  ;; ════════════════════════════════════════════════════════════════════════
  ;; 3. ELEMENT-WISE BINARY & UNARY SIMD KERNELS (f32x4 and f64x2)
  ;; ════════════════════════════════════════════════════════════════════════
  ${binF32("add_f32", "f32x4.add", "f32.add")}
  ${binF32("sub_f32", "f32x4.sub", "f32.sub")}
  ${binF32("mul_f32", "f32x4.mul", "f32.mul")}
  ${binF32("div_f32", "f32x4.div", "f32.div")}
  ${binF32("max_f32_bin", "f32x4.max", "f32.max")}
  ${binF32("min_f32_bin", "f32x4.min", "f32.min")}

  ${binF64("add_f64", "f64x2.add", "f64.add")}
  ${binF64("sub_f64", "f64x2.sub", "f64.sub")}
  ${binF64("mul_f64", "f64x2.mul", "f64.mul")}
  ${binF64("div_f64", "f64x2.div", "f64.div")}
  ${binF64("max_f64", "f64x2.max", "f64.max")}
  ${binF64("min_f64", "f64x2.min", "f64.min")}

  ${unF32("round_f32", "f32x4.nearest", "f32.nearest")}
  ${unF32("floor_f32", "f32x4.floor", "f32.floor")}
  ${unF32("ceil_f32", "f32x4.ceil", "f32.ceil")}
  ${unF32("trunc_f32", "f32x4.trunc", "f32.trunc")}
  ${unF32("sqrt_f32", "f32x4.sqrt", "f32.sqrt")}
  ${unF32("abs_f32", "f32x4.abs", "f32.abs")}
  ${unF32("neg_f32", "f32x4.neg", "f32.neg")}

  ${unF64("round_f64", "f64x2.nearest", "f64.nearest")}
  ${unF64("floor_f64", "f64x2.floor", "f64.floor")}
  ${unF64("ceil_f64", "f64x2.ceil", "f64.ceil")}
  ${unF64("trunc_f64", "f64x2.trunc", "f64.trunc")}
  ${unF64("sqrt_f64", "f64x2.sqrt", "f64.sqrt")}
  ${unF64("abs_f64", "f64x2.abs", "f64.abs")}
  ${unF64("neg_f64", "f64x2.neg", "f64.neg")}

  ;; square_f32: out[i] = a[i] * a[i]
  (func (export "square_f32") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $v v128) (local $s f32)
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $v (v128.load (i32.add (local.get $a) (local.get $i))))
        (v128.store (i32.add (local.get $out) (local.get $i)) (f32x4.mul (local.get $v) (local.get $v)))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $s (f32.load (i32.add (local.get $a) (local.get $i))))
        (f32.store (i32.add (local.get $out) (local.get $i)) (f32.mul (local.get $s) (local.get $s)))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; recip_f32: out[i] = 1 / a[i]
  (func (export "recip_f32") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $one v128)
    (local.set $one (f32x4.splat (f32.const 1)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (f32x4.div (local.get $one) (v128.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i)) (f32.div (f32.const 1) (f32.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; rsqrt_f32: out[i] = 1 / sqrt(a[i])
  (func (export "rsqrt_f32") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $one v128)
    (local.set $one (f32x4.splat (f32.const 1)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (f32x4.div (local.get $one) (f32x4.sqrt (v128.load (i32.add (local.get $a) (local.get $i))))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i)) (f32.div (f32.const 1) (f32.sqrt (f32.load (i32.add (local.get $a) (local.get $i))))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; relu_f32: out[i] = max(a[i], 0) with NaN propagation (f32x4.max propagates NaN!)
  (func (export "relu_f32") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $zero v128)
    (local.set $zero (f32x4.splat (f32.const 0)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (f32x4.max (v128.load (i32.add (local.get $a) (local.get $i))) (local.get $zero)))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i)) (f32.max (f32.load (i32.add (local.get $a) (local.get $i))) (f32.const 0)))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; clip_f32: out[i] = min(max(a[i], lo), hi) with NaN propagation
  (func (export "clip_f32") (param $a i32) (param $out i32) (param $n i32) (param $lo f32) (param $hi f32)
    (local $i i32) (local $end i32) (local $vlo v128) (local $vhi v128)
    (local.set $vlo (f32x4.splat (local.get $lo)))
    (local.set $vhi (f32x4.splat (local.get $hi)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (f32x4.min (f32x4.max (v128.load (i32.add (local.get $a) (local.get $i))) (local.get $vlo)) (local.get $vhi)))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i)) (f32.min (f32.max (f32.load (i32.add (local.get $a) (local.get $i))) (local.get $lo)) (local.get $hi)))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; ════════════════════════════════════════════════════════════════════════
  ;; 4. VECTORIZED f32x4 TRANSCENDENTALS (within 4 ULP, exact edge cases)
  ;; ════════════════════════════════════════════════════════════════════════

  ;; Internal helper: fast f32x4 exp(x) for |x| <= 87 (degree-6 polynomial)
  (func $exp4_fast (param $x v128) (result v128)
    (local $k v128) (local $r v128) (local $p v128) (local $pow2k v128)
    (local.set $k (f32x4.nearest (f32x4.mul (local.get $x) (f32x4.splat (f32.const 1.4426950408889634)))))
    (local.set $r (f32x4.sub (local.get $x) (f32x4.mul (local.get $k) (f32x4.splat (f32.const 0.693145751953125)))))
    (local.set $r (f32x4.sub (local.get $r) (f32x4.mul (local.get $k) (f32x4.splat (f32.const 1.428606765330187e-6)))))
    (local.set $p (f32x4.add (f32x4.splat (f32.const 0.008333334)) (f32x4.mul (local.get $r) (f32x4.splat (f32.const 0.0013888889)))))
    (local.set $p (f32x4.add (f32x4.splat (f32.const 0.041666668)) (f32x4.mul (local.get $r) (local.get $p))))
    (local.set $p (f32x4.add (f32x4.splat (f32.const 0.16666667)) (f32x4.mul (local.get $r) (local.get $p))))
    (local.set $p (f32x4.add (f32x4.splat (f32.const 0.5)) (f32x4.mul (local.get $r) (local.get $p))))
    (local.set $p (f32x4.add (f32x4.splat (f32.const 1.0)) (f32x4.mul (local.get $r) (local.get $p))))
    (local.set $p (f32x4.add (f32x4.splat (f32.const 1.0)) (f32x4.mul (local.get $r) (local.get $p))))
    (local.set $pow2k (i32x4.shl (i32x4.add (i32x4.trunc_sat_f32x4_s (local.get $k)) (i32x4.splat (i32.const 127))) (i32.const 23)))
    (f32x4.mul (local.get $p) (local.get $pow2k))
  )

  ;; exp(x) - 1 for |x| <= 87. The sign bit of x is copied so that -0 stays -0.
  (func $expm14 (param $x v128) (result v128)
    ${declare(["k", "r", "e", "t", "signBit", ...Object.keys(EXPM1_CONSTANTS)])}
    ${init({ ...SIGN_BIT, ...EXPM1_CONSTANTS })}
    ${setExpm1(get("x"))}
    ${orSign(get("t"), "x")}
  )

  ;; Scalar safe exp_f32 for any float32 (handles subnormals, overflow, underflow, NaN, +-Inf)
  (func $exp1_safe (param $x f32) (result f32)
    (local $k f32) (local $ki i32) (local $r f32) (local $p f32) (local $s f32)
    (if (f32.ne (local.get $x) (local.get $x)) (then (return (local.get $x))))
    (if (f32.gt (local.get $x) (f32.const 88.72283905206835)) (then (return (f32.const inf))))
    (if (f32.lt (local.get $x) (f32.const -103.97207708399179)) (then (return (f32.const 0))))
    (local.set $k (f32.nearest (f32.mul (local.get $x) (f32.const 1.4426950408889634))))
    (local.set $r (f32.sub (f32.sub (local.get $x) (f32.mul (local.get $k) (f32.const 0.693145751953125))) (f32.mul (local.get $k) (f32.const 1.428606765330187e-6))))
    (local.set $p (f32.add (f32.const 0.008333334) (f32.mul (local.get $r) (f32.const 0.0013888889))))
    (local.set $p (f32.add (f32.const 0.041666668) (f32.mul (local.get $r) (local.get $p))))
    (local.set $p (f32.add (f32.const 0.16666667) (f32.mul (local.get $r) (local.get $p))))
    (local.set $p (f32.add (f32.const 0.5) (f32.mul (local.get $r) (local.get $p))))
    (local.set $p (f32.add (f32.const 1.0) (f32.mul (local.get $r) (local.get $p))))
    (local.set $p (f32.add (f32.const 1.0) (f32.mul (local.get $r) (local.get $p))))
    (local.set $ki (i32.trunc_sat_f32_s (local.get $k)))
    (if (i32.gt_s (local.get $ki) (i32.const 127))
      (then
        (local.set $s (f32.reinterpret_i32 (i32.shl (i32.add (i32.sub (local.get $ki) (i32.const 64)) (i32.const 127)) (i32.const 23))))
        (return (f32.mul (f32.mul (local.get $p) (local.get $s)) (f32.const 1.8446744073709552e19)))
      )
    )
    (if (i32.lt_s (local.get $ki) (i32.const -126))
      (then
        (local.set $s (f32.reinterpret_i32 (i32.shl (i32.add (i32.add (local.get $ki) (i32.const 64)) (i32.const 127)) (i32.const 23))))
        (return (f32.mul (f32.mul (local.get $p) (local.get $s)) (f32.const 5.421010862427522e-20)))
      )
    )
    (f32.mul (local.get $p) (f32.reinterpret_i32 (i32.shl (i32.add (local.get $ki) (i32.const 127)) (i32.const 23))))
  )

  (func (export "exp_f32") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $x v128) (local $lim v128)
    (local.set $lim (f32x4.splat (f32.const 87.0)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $x (v128.load (i32.add (local.get $a) (local.get $i))))
        (if (i32x4.all_true (f32x4.le (f32x4.abs (local.get $x)) (local.get $lim)))
          (then
            (v128.store (i32.add (local.get $out) (local.get $i)) (call $exp4_fast (local.get $x)))
          )
          (else
            (f32.store (i32.add (local.get $out) (local.get $i)) (call $exp1_safe (f32.load (i32.add (local.get $a) (local.get $i)))))
            (f32.store offset=4 (i32.add (local.get $out) (local.get $i)) (call $exp1_safe (f32.load offset=4 (i32.add (local.get $a) (local.get $i)))))
            (f32.store offset=8 (i32.add (local.get $out) (local.get $i)) (call $exp1_safe (f32.load offset=8 (i32.add (local.get $a) (local.get $i)))))
            (f32.store offset=12 (i32.add (local.get $out) (local.get $i)) (call $exp1_safe (f32.load offset=12 (i32.add (local.get $a) (local.get $i)))))
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i)) (call $exp1_safe (f32.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; sigmoid_f32: 1 / (1 + exp(-x)), stable for all x
  (func (export "sigmoid_f32") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $x v128) (local $ax v128) (local $e v128) (local $one v128) (local $lim v128)
    (local $xs f32) (local $es f32)
    (local.set $one (f32x4.splat (f32.const 1.0)))
    (local.set $lim (f32x4.splat (f32.const 87.0)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $x (v128.load (i32.add (local.get $a) (local.get $i))))
        (local.set $ax (f32x4.abs (local.get $x)))
        (if (i32x4.all_true (f32x4.le (local.get $ax) (local.get $lim)))
          (then
            (local.set $e (call $exp4_fast (f32x4.neg (local.get $ax))))
            (v128.store (i32.add (local.get $out) (local.get $i))
              (f32x4.div
                (v128.bitselect (local.get $one) (local.get $e) (f32x4.ge (local.get $x) (f32x4.splat (f32.const 0))))
                (f32x4.add (local.get $one) (local.get $e))))
          )
          (else
            (local.set $xs (f32.load (i32.add (local.get $a) (local.get $i))))
            (local.set $es (call $exp1_safe (f32.neg (f32.abs (local.get $xs)))))
            (f32.store (i32.add (local.get $out) (local.get $i)) (f32.div (select (f32.const 1) (local.get $es) (f32.ge (local.get $xs) (f32.const 0))) (f32.add (f32.const 1) (local.get $es))))
            (local.set $xs (f32.load offset=4 (i32.add (local.get $a) (local.get $i))))
            (local.set $es (call $exp1_safe (f32.neg (f32.abs (local.get $xs)))))
            (f32.store offset=4 (i32.add (local.get $out) (local.get $i)) (f32.div (select (f32.const 1) (local.get $es) (f32.ge (local.get $xs) (f32.const 0))) (f32.add (f32.const 1) (local.get $es))))
            (local.set $xs (f32.load offset=8 (i32.add (local.get $a) (local.get $i))))
            (local.set $es (call $exp1_safe (f32.neg (f32.abs (local.get $xs)))))
            (f32.store offset=8 (i32.add (local.get $out) (local.get $i)) (f32.div (select (f32.const 1) (local.get $es) (f32.ge (local.get $xs) (f32.const 0))) (f32.add (f32.const 1) (local.get $es))))
            (local.set $xs (f32.load offset=12 (i32.add (local.get $a) (local.get $i))))
            (local.set $es (call $exp1_safe (f32.neg (f32.abs (local.get $xs)))))
            (f32.store offset=12 (i32.add (local.get $out) (local.get $i)) (f32.div (select (f32.const 1) (local.get $es) (f32.ge (local.get $xs) (f32.const 0))) (f32.add (f32.const 1) (local.get $es))))
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $xs (f32.load (i32.add (local.get $a) (local.get $i))))
        (local.set $es (call $exp1_safe (f32.neg (f32.abs (local.get $xs)))))
        (f32.store (i32.add (local.get $out) (local.get $i)) (f32.div (select (f32.const 1) (local.get $es) (f32.ge (local.get $xs) (f32.const 0))) (f32.add (f32.const 1) (local.get $es))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; tanh_f32: (Taylor for |x|<0.25, (1-exp(-2|x|))/(1+exp(-2|x|)) for 0.25<=|x|<9.5, +-1 for >=9.5)
  (func $tanh1_safe (param $x f32) (result f32)
    (local $ax f32) (local $x2 f32) (local $e f32) (local $r f32)
    (if (f32.ne (local.get $x) (local.get $x)) (then (return (local.get $x))))
    (local.set $ax (f32.abs (local.get $x)))
    (if (f32.ge (local.get $ax) (f32.const 9.5)) (then (return (f32.copysign (f32.const 1.0) (local.get $x)))))
    (if (f32.lt (local.get $ax) (f32.const 0.25))
      (then
        (local.set $x2 (f32.mul (local.get $x) (local.get $x)))
        (local.set $r (f32.add (f32.const -0.053968254) (f32.mul (local.get $x2) (f32.const 0.021869488))))
        (local.set $r (f32.add (f32.const 0.13333334) (f32.mul (local.get $x2) (local.get $r))))
        (local.set $r (f32.add (f32.const -0.33333334) (f32.mul (local.get $x2) (local.get $r))))
        (return (f32.copysign (f32.add (local.get $x) (f32.mul (f32.mul (local.get $x) (local.get $x2)) (local.get $r))) (local.get $x)))
      )
    )
    (local.set $e (call $exp1_safe (f32.mul (f32.const -2.0) (local.get $ax))))
    (f32.copysign (f32.div (f32.sub (f32.const 1.0) (local.get $e)) (f32.add (f32.const 1.0) (local.get $e))) (local.get $x))
  )

${guardedKernel({
  name: "tanh_f32",
  constants: {
    ...EXP_REDUCTION,
    ...SIGN_BIT,
    limit: f4("40.0"),
    flat: f4("9.5"),
    minusTwo: f4("-2.0"),
    quarter: f4("0.25"),
    t1: f4("-0.33333334"),
    t2: f4("0.13333334"),
    t3: f4("-0.053968254"),
    t4: f4("0.021869488"),
  },
  locals: ["k", "r", "e", "ax", "xx"],
  guard: absAtMost("x", "limit"),
  fast: {
    // |x| >= 0.25: (1 - e) / (1 + e) with e = exp(-2 |x|), clamped where the result is 1.
    // |x| < 0.25: the Taylor series. Both take the sign of x, which also keeps tanh(-0) = -0.
    steps: `${set("ax", `(f32x4.abs ${get("x")})`)}
            ${setExp(mul(get("minusTwo"), `(f32x4.min ${get("ax")} ${get("flat")})`))}
            ${set("xx", mul(get("x"), get("x")))}`,
    value: orSign(
      `(v128.bitselect
              ${add(get("x"), mul(mul(get("x"), get("xx")), poly("xx", ["t1", "t2", "t3", "t4"])))}
              ${div(sub(get("one"), get("e")), add(get("one"), get("e")))}
              (f32x4.lt ${get("ax")} ${get("quarter")}))`,
      "x"
    ),
  },
  safe: (x) => `(call $tanh1_safe ${x})`,
})}
  ;; log_b(x) of four positive normal values, for the scalar paths
  (func $log4_fast (param $x v128) (param $hi v128) (param $lo v128) (param $scale v128) (result v128)
    ${declare([...LOG_LOCALS, ...Object.keys(LOG_CONSTANTS)])}
    ${init(LOG_CONSTANTS)}
    ${logOf(get("x"), "hi", "lo", "scale").steps}
    ${logOf(get("x"), "hi", "lo", "scale").value}
  )

  ;; Scalar log_b(x) for any float32 (handles zero, negative, subnormal, infinite and NaN input)
  (func $log1_safe (param $x f32) (param $hi f32) (param $lo f32) (param $scale f32) (result f32)
    (local $shift f32)
    (if (f32.ne (local.get $x) (local.get $x)) (then (return (local.get $x))))
    (if (f32.lt (local.get $x) (f32.const 0)) (then (return (f32.const nan))))
    (if (f32.eq (local.get $x) (f32.const 0)) (then (return (f32.const -inf))))
    (if (f32.eq (local.get $x) (f32.const inf)) (then (return (f32.const inf))))
    (if (f32.lt (local.get $x) (f32.const 1.1754943508222875e-38))
      (then
        (local.set $x (f32.mul (local.get $x) (f32.const 16777216.0)))
        (local.set $shift (f32.const 24.0))
      )
    )
    (f32.sub
      (f32x4.extract_lane 0 (call $log4_fast (f32x4.splat (local.get $x)) (f32x4.splat (local.get $hi)) (f32x4.splat (local.get $lo)) (f32x4.splat (local.get $scale))))
      (f32.add (f32.mul (local.get $shift) (local.get $hi)) (f32.mul (local.get $shift) (local.get $lo))))
  )

  ;; log_f32: log_b(x) for the base described by hi + lo = log_b(2) and scale = log_b(e)
${guardedKernel({
  name: "log_f32",
  params: "(param $hi f32) (param $lo f32) (param $scale f32)",
  constants: {
    ...LOG_CONSTANTS,
    minNormal: f4("1.1754943508222875e-38"),
    infinity: f4("inf"),
    his: "(f32x4.splat (local.get $hi))",
    los: "(f32x4.splat (local.get $lo))",
    scales: "(f32x4.splat (local.get $scale))",
  },
  locals: LOG_LOCALS,
  guard: `(v128.and (f32x4.ge ${get("x")} ${get("minNormal")}) (f32x4.lt ${get("x")} ${get("infinity")}))`,
  fast: logOf(get("x"), "his", "los", "scales"),
  safe: (x) => `(call $log1_safe ${x} (local.get $hi) (local.get $lo) (local.get $scale))`,
})}
  ;; sin_cos_f32: mode 0 = sin, mode 1 = cos. Returns 1 if all inputs were in [-8192, 8192] (Cody-Waite reduction),
  ;; or 0 if any input exceeded 8192 or was NaN/Inf (caller falls back to Math.sin/Math.cos for exact Payne-Hanek).
  (func (export "sincos_f32") (param $a i32) (param $out i32) (param $n i32) (param $isCos i32) (result i32)
    (local $i i32) (local $end i32) (local $x v128) (local $lim v128)
    (local $q v128) (local $ni v128) (local $r v128) (local $r2 v128) (local $sr v128) (local $cr v128)
    (local $useCos v128) (local $negMask v128) (local $res v128)
    (local $xs f32) (local $qs f32) (local $ns i32) (local $rs f32) (local $r2s f32) (local $val f32)
    (local $twoOverPi v128) (local $p1 v128) (local $p2 v128) (local $p3 v128) (local $p4 v128) (local $s3 v128) (local $s4 v128) (local $s2 v128) (local $s1 v128) (local $c3 v128) (local $c4 v128) (local $c2 v128) (local $c1 v128) (local $one v128) (local $quarter v128) (local $oneBit v128) (local $twoBit v128) (local $none v128)
    (local $zero f32) (local $zeroV v128)

    ;; sin(x) returns x itself for x = +-0. In cos mode the NaN never compares equal.
    (local.set $zero (select (f32.const nan) (f32.const 0) (local.get $isCos)))
    (local.set $zeroV (f32x4.splat (local.get $zero)))
    (local.set $lim (f32x4.splat (f32.const 8192.0)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (local.set $twoOverPi (f32x4.splat (f32.const 0.6366197723675814)))
    (local.set $p1 (f32x4.splat (f32.const 1.5703125)))
    (local.set $p2 (f32x4.splat (f32.const 0.0004837512969970703)))
    (local.set $p3 (f32x4.splat (f32.const 7.549533620476723e-8)))
    (local.set $p4 (f32x4.splat (f32.const 2.5633440682570896e-12)))
    (local.set $s3 (f32x4.splat (f32.const -1.984127e-4)))
    (local.set $s4 (f32x4.splat (f32.const 2.7557319e-6)))
    (local.set $s2 (f32x4.splat (f32.const 8.3333338e-3)))
    (local.set $s1 (f32x4.splat (f32.const -1.6666667e-1)))
    (local.set $c3 (f32x4.splat (f32.const -1.3888889e-3)))
    (local.set $c4 (f32x4.splat (f32.const 2.4801588e-5)))
    (local.set $c2 (f32x4.splat (f32.const 4.1666668e-2)))
    (local.set $c1 (f32x4.splat (f32.const -0.5)))
    (local.set $one (f32x4.splat (f32.const 1.0)))
    (local.set $quarter (i32x4.splat (local.get $isCos)))
    (local.set $oneBit (i32x4.splat (i32.const 1)))
    (local.set $twoBit (i32x4.splat (i32.const 2)))
    (local.set $none (i32x4.splat (i32.const 0)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $x (v128.load (i32.add (local.get $a) (local.get $i))))
        (if (i32.eqz (i32x4.all_true (f32x4.le (f32x4.abs (local.get $x)) (local.get $lim))))
          (then (return (i32.const 0)))
        )
        (local.set $q (f32x4.nearest (f32x4.mul (local.get $x) (local.get $twoOverPi))))
        (local.set $ni (i32x4.add (i32x4.trunc_sat_f32x4_s (local.get $q)) (local.get $quarter)))
        ;; 4-part Cody-Waite reduction mod pi/2. The first three parts have at most 11 significant
        ;; bits and |q| < 2^13, so their products with q are exact in float32.
        (local.set $r (f32x4.sub (local.get $x) (f32x4.mul (local.get $q) (local.get $p1))))
        (local.set $r (f32x4.sub (local.get $r) (f32x4.mul (local.get $q) (local.get $p2))))
        (local.set $r (f32x4.sub (local.get $r) (f32x4.mul (local.get $q) (local.get $p3))))
        (local.set $r (f32x4.sub (local.get $r) (f32x4.mul (local.get $q) (local.get $p4))))
        (local.set $r2 (f32x4.mul (local.get $r) (local.get $r)))
        ;; sin(r)
        (local.set $sr (f32x4.add (local.get $s3) (f32x4.mul (local.get $r2) (local.get $s4))))
        (local.set $sr (f32x4.add (local.get $s2) (f32x4.mul (local.get $r2) (local.get $sr))))
        (local.set $sr (f32x4.add (local.get $s1) (f32x4.mul (local.get $r2) (local.get $sr))))
        (local.set $sr (f32x4.add (local.get $r) (f32x4.mul (f32x4.mul (local.get $r) (local.get $r2)) (local.get $sr))))
        ;; cos(r)
        (local.set $cr (f32x4.add (local.get $c3) (f32x4.mul (local.get $r2) (local.get $c4))))
        (local.set $cr (f32x4.add (local.get $c2) (f32x4.mul (local.get $r2) (local.get $cr))))
        (local.set $cr (f32x4.add (local.get $c1) (f32x4.mul (local.get $r2) (local.get $cr))))
        (local.set $cr (f32x4.add (local.get $one) (f32x4.mul (local.get $r2) (local.get $cr))))
        ;; Select cos when (ni & 1) != 0, flip sign when (ni & 2) != 0
        (local.set $useCos (i32x4.ne (v128.and (local.get $ni) (local.get $oneBit)) (local.get $none)))
        (local.set $res (v128.bitselect (local.get $cr) (local.get $sr) (local.get $useCos)))
        (local.set $negMask (i32x4.shl (v128.and (local.get $ni) (local.get $twoBit)) (i32.const 30)))
        (v128.store (i32.add (local.get $out) (local.get $i))
          (v128.bitselect (local.get $x) (v128.xor (local.get $res) (local.get $negMask)) (f32x4.eq (local.get $x) (local.get $zeroV))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $xs (f32.load (i32.add (local.get $a) (local.get $i))))
        (if (i32.eqz (f32.le (f32.abs (local.get $xs)) (f32.const 8192.0))) (then (return (i32.const 0))))
        (local.set $qs (f32.nearest (f32.mul (local.get $xs) (f32.const 0.6366197723675814))))
        (local.set $ns (i32.add (i32.trunc_sat_f32_s (local.get $qs)) (local.get $isCos)))
        (local.set $rs (f32.sub (f32.sub (f32.sub (f32.sub (local.get $xs) (f32.mul (local.get $qs) (f32.const 1.5703125))) (f32.mul (local.get $qs) (f32.const 0.0004837512969970703))) (f32.mul (local.get $qs) (f32.const 7.549533620476723e-8))) (f32.mul (local.get $qs) (f32.const 2.5633440682570896e-12))))
        (local.set $r2s (f32.mul (local.get $rs) (local.get $rs)))
        (if (i32.and (local.get $ns) (i32.const 1))
          (then
            (local.set $val (f32.add (f32.const 1.0) (f32.mul (local.get $r2s) (f32.add (f32.const -0.5) (f32.mul (local.get $r2s) (f32.add (f32.const 4.1666668e-2) (f32.mul (local.get $r2s) (f32.add (f32.const -1.3888889e-3) (f32.mul (local.get $r2s) (f32.const 2.4801588e-5))))))))))
          )
          (else
            (local.set $val (f32.add (local.get $rs) (f32.mul (f32.mul (local.get $rs) (local.get $r2s)) (f32.add (f32.const -1.6666667e-1) (f32.mul (local.get $r2s) (f32.add (f32.const 8.3333338e-3) (f32.mul (local.get $r2s) (f32.add (f32.const -1.984127e-4) (f32.mul (local.get $r2s) (f32.const 2.7557319e-6))))))))))
          )
        )
        (if (i32.and (local.get $ns) (i32.const 2)) (then (local.set $val (f32.neg (local.get $val)))))
        (f32.store (i32.add (local.get $out) (local.get $i)) (select (local.get $xs) (local.get $val) (f32.eq (local.get $xs) (local.get $zero))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
    (i32.const 1)
  )

  ;; ════════════════════════════════════════════════════════════════════════
  ;; 5. FLOAT CLASSIFICATION (isnan / isinf / isfinite -> Uint8Array!)
  ;; ════════════════════════════════════════════════════════════════════════

  ;; classify_f32: mode 0=isnan, 1=isinf, 2=isfinite -> writes 0/1 bytes to out!
  (func (export "classify_f32") (param $a i32) (param $out i32) (param $n i32) (param $mode i32)
    (local $i i32) (local $end4 i32) (local $v v128) (local $m v128) (local $infV v128) (local $s f32)
    (local.set $infV (f32x4.splat (f32.const inf)))
    (local.set $end4 (i32.and (local.get $n) (i32.const -4)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end4)))
        (local.set $v (v128.load (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 2)))))
        (if (i32.eq (local.get $mode) (i32.const 0))
          (then (local.set $m (f32x4.ne (local.get $v) (local.get $v))))
          (else
            (if (i32.eq (local.get $mode) (i32.const 1))
              (then (local.set $m (f32x4.eq (f32x4.abs (local.get $v)) (local.get $infV))))
              (else (local.set $m (f32x4.lt (f32x4.abs (local.get $v)) (local.get $infV))))
            )
          )
        )
        ;; Narrow 4 x i32 (-1 or 0) masks to 4 bytes (1 or 0) using i8x16.shuffle + & 1!
        (i32.store (i32.add (local.get $out) (local.get $i))
          (i32.and
            (i32x4.extract_lane 0 (i8x16.shuffle 0 4 8 12 0 0 0 0 0 0 0 0 0 0 0 0 (local.get $m) (local.get $m)))
            (i32.const 0x01010101)))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $l)
      )
    )
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $s (f32.load (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 2)))))
        (i32.store8 (i32.add (local.get $out) (local.get $i))
          (if (result i32) (i32.eq (local.get $mode) (i32.const 0))
            (then (f32.ne (local.get $s) (local.get $s)))
            (else
              (if (result i32) (i32.eq (local.get $mode) (i32.const 1))
                (then (f32.eq (f32.abs (local.get $s)) (f32.const inf)))
                (else (f32.lt (f32.abs (local.get $s)) (f32.const inf)))
              )
            )
          ))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $lt)
      )
    )
  )

  ;; ════════════════════════════════════════════════════════════════════════
  ;; 6. REDUCTIONS (zero output copy! exact f64 accumulation)
  ;; ════════════════════════════════════════════════════════════════════════

  ${sumF32()}

  ;; Pairwise Euclidean distances
  ${euclideanF64()}

  ;; product_to_euclidean_f64(c, xNorms, yNorms, n, m): replaces the products C[n, m] = X @ Y^T by
  ;; sqrt(|x|^2 + |y|^2 - 2 x.y). That loses its accuracy when two rows are close together relative
  ;; to their length, so distances whose square is at most 2^-10 of |x|^2 + |y|^2 become NaN
  ;; instead. The result is the number of the others, whose relative error is near 1e3 * k * 2^-53.
  (func (export "product_to_euclidean_f64")
    (param $c i32) (param $xNorms i32) (param $yNorms i32) (param $n i32) (param $m i32) (result i32)
    (local $j i32) (local $even i32) (local $width i32) (local $endX i32) (local $exact i64)
    ${declare(["x", "limit", "nan", "scale", "square", "keep", "count"])}
    (local.set $limit (f64x2.splat (f64.const 0.0009765625)))
    (local.set $nan (f64x2.splat (f64.const nan)))
    (local.set $width (i32.shl (local.get $m) (i32.const 3)))
    (local.set $even (i32.and (local.get $width) (i32.const -16)))
    (local.set $endX (i32.add (local.get $xNorms) (i32.shl (local.get $n) (i32.const 3))))
    (block $di
      (loop $li
        (br_if $di (i32.ge_u (local.get $xNorms) (local.get $endX)))
        (local.set $x (v128.load64_splat (local.get $xNorms)))
        (local.set $j (i32.const 0))
        (block $dj
          (loop $lj
            (br_if $dj (i32.ge_u (local.get $j) (local.get $even)))
            ${distanceFromProduct("v128.load")}
            (local.set $count (i64x2.sub (local.get $count) (local.get $keep)))
            (v128.store (i32.add (local.get $c) (local.get $j)) (local.get $square))
            (local.set $j (i32.add (local.get $j) (i32.const 16)))
            (br $lj)
          )
        )
        (if (i32.and (local.get $m) (i32.const 1))
          (then
            ${distanceFromProduct("v128.load64_splat")}
            (local.set $exact (i64.sub (local.get $exact) (i64x2.extract_lane 0 (local.get $keep))))
            (v128.store64_lane 0 (i32.add (local.get $c) (local.get $j)) (local.get $square))
          )
        )
        (local.set $c (i32.add (local.get $c) (local.get $width)))
        (local.set $xNorms (i32.add (local.get $xNorms) (i32.const 8)))
        (br $li)
      )
    )
    (i32.wrap_i64 (i64.add (local.get $exact)
      (i64.add (i64x2.extract_lane 0 (local.get $count)) (i64x2.extract_lane 1 (local.get $count)))))
  )

  ;; Finiteness checks for the products and their inputs
  ${allFinite("f32", 2)}
  ${allFinite("f64", 3)}

  ;; Largest and smallest value of n >= 1 values. max and min propagate NaN, nanmax and nanmin skip it.
${["f32", "f64"].flatMap((type) => [extreme("nanmax", type), extreme("nanmin", type)]).join("\n")}
${extreme("max", "f32")}
${extreme("min", "f32")}

  ;; sumsq_centered_f32: sum((a[i] - mean)^2) in f64 (for variance / std / norm!)
  (func (export "sumsq_centered_f32") (param $a i32) (param $n i32) (param $mean f64) (result f64)
    (local $i i32) (local $end i32) (local $v v128) (local $d0 v128) (local $d1 v128)
    (local $mV v128) (local $acc0 v128) (local $acc1 v128) (local $s f64) (local $df f64)
    (local.set $mV (f64x2.splat (local.get $mean)))
    (local.set $acc0 (f64x2.splat (f64.const 0)))
    (local.set $acc1 (f64x2.splat (f64.const 0)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $v (v128.load (i32.add (local.get $a) (local.get $i))))
        (local.set $d0 (f64x2.sub (f64x2.promote_low_f32x4 (local.get $v)) (local.get $mV)))
        (local.set $d1 (f64x2.sub (f64x2.promote_low_f32x4 (i8x16.shuffle 8 9 10 11 12 13 14 15 0 0 0 0 0 0 0 0 (local.get $v) (local.get $v))) (local.get $mV)))
        (local.set $acc0 (f64x2.add (local.get $acc0) (f64x2.mul (local.get $d0) (local.get $d0))))
        (local.set $acc1 (f64x2.add (local.get $acc1) (f64x2.mul (local.get $d1) (local.get $d1))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $acc0 (f64x2.add (local.get $acc0) (local.get $acc1)))
    (local.set $s (f64.add (f64x2.extract_lane 0 (local.get $acc0)) (f64x2.extract_lane 1 (local.get $acc0))))
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $df (f64.sub (f64.promote_f32 (f32.load (i32.add (local.get $a) (local.get $i)))) (local.get $mean)))
        (local.set $s (f64.add (local.get $s) (f64.mul (local.get $df) (local.get $df))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
    (local.get $s)
  )

  ;; sumsq_f64: sum(a[i]^2) in f64 (for Frobenius norm!)
  (func (export "sumsq_f64") (param $a i32) (param $n i32) (result f64)
    (local $i i32) (local $end i32) (local $v0 v128) (local $v1 v128) (local $acc0 v128) (local $acc1 v128) (local $s f64) (local $x f64)
    (local.set $acc0 (f64x2.splat (f64.const 0)))
    (local.set $acc1 (f64x2.splat (f64.const 0)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 3)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $v0 (v128.load (i32.add (local.get $a) (local.get $i))))
        (local.set $v1 (v128.load offset=16 (i32.add (local.get $a) (local.get $i))))
        (local.set $acc0 (f64x2.add (local.get $acc0) (f64x2.mul (local.get $v0) (local.get $v0))))
        (local.set $acc1 (f64x2.add (local.get $acc1) (f64x2.mul (local.get $v1) (local.get $v1))))
        (local.set $i (i32.add (local.get $i) (i32.const 32)))
        (br $l)
      )
    )
    (local.set $acc0 (f64x2.add (local.get $acc0) (local.get $acc1)))
    (local.set $s (f64.add (f64x2.extract_lane 0 (local.get $acc0)) (f64x2.extract_lane 1 (local.get $acc0))))
    (local.set $end (i32.shl (local.get $n) (i32.const 3)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $x (f64.load (i32.add (local.get $a) (local.get $i))))
        (local.set $s (f64.add (local.get $s) (f64.mul (local.get $x) (local.get $x))))
        (local.set $i (i32.add (local.get $i) (i32.const 8)))
        (br $lt)
      )
    )
    (local.get $s)
  )

  ;; ════════════════════════════════════════════════════════════════════════
  ;; 7. EXTRA TRANSCENDENTALS, COMPARISONS & ARANGE
  ;; ════════════════════════════════════════════════════════════════════════

  ;; expm1_f32: exp(x) - 1 without cancellation
  (func $expm1_1_safe (param $x f32) (result f32)
    (if (f32.le (f32.abs (local.get $x)) (f32.const 87.0))
      (then (return (f32x4.extract_lane 0 (call $expm14 (f32x4.splat (local.get $x)))))))
    (f32.sub (call $exp1_safe (local.get $x)) (f32.const 1.0))
  )

${guardedKernel({
  name: "expm1_f32",
  constants: { ...EXPM1_CONSTANTS, ...SIGN_BIT, ...LIMIT_87 },
  locals: ["k", "r", "e", "t"],
  guard: absAtMost("x", "limit"),
  fast: { steps: setExpm1(get("x")), value: orSign(get("t"), "x") },
  safe: (x) => `(call $expm1_1_safe ${x})`,
})}
  ;; log1p_f32: ln(u) + c / u, where u = 1 + x is rounded and c = (1 + x) - u is its exact rounding
  ;; error, so small x keeps full precision. Needs 0 < u < inf. The sign bit of x is copied so that
  ;; -0 stays -0.
  (func $log1p4 (param $x v128) (param $u v128) (result v128)
    ${declare(["b", ...LOG_LOCALS, ...Object.keys({ ...LOG_CONSTANTS, ...LN2, ...SIGN_BIT })])}
    ${init({ ...LOG_CONSTANTS, ...LN2, ...SIGN_BIT })}
    ${LOG1P.steps}
    ${LOG1P.value}
  )

  (func $log1p_1_safe (param $x f32) (result f32)
    (local $u f32)
    (local.set $u (f32.add (f32.const 1.0) (local.get $x)))
    (if (i32.and (f32.gt (local.get $u) (f32.const 0)) (f32.lt (local.get $u) (f32.const inf)))
      (then (return (f32x4.extract_lane 0 (call $log1p4 (f32x4.splat (local.get $x)) (f32x4.splat (local.get $u)))))))
    (call $log1_safe (local.get $u) (f32.const 0.693145751953125) (f32.const 1.428606765330187e-6) (f32.const 1.0))
  )

${guardedKernel({
  name: "log1p_f32",
  constants: { ...LOG_CONSTANTS, ...LN2, ...SIGN_BIT, zero: f4("0"), infinity: f4("inf") },
  locals: ["u", "b", ...LOG_LOCALS],
  guard: `(v128.and
            (f32x4.gt (local.tee $u ${add(get("one"), get("x"))}) ${get("zero")})
            (f32x4.lt ${get("u")} ${get("infinity")}))`,
  fast: LOG1P,
  safe: (x) => `(call $log1p_1_safe ${x})`,
})}
  ;; sinh (mode 0) and cosh (mode 1) of any float32
  (func $hyp1_safe (param $x f32) (param $isCosh i32) (result f32)
    (local $ax f32) (local $t f32)
    (if (f32.ne (local.get $x) (local.get $x)) (then (return (local.get $x))))
    (local.set $ax (f32.abs (local.get $x)))
    (if (f32.gt (local.get $ax) (f32.const 87.0))
      (then
        ;; exp(|x| / 2)^2 / 2 is finite up to the overflow limit near 89.4, and |x| / 2 is exact
        (local.set $t (call $exp1_safe (f32.mul (local.get $ax) (f32.const 0.5))))
        (local.set $t (f32.mul (f32.mul (local.get $t) (f32.const 0.5)) (local.get $t)))
      )
      (else
        (if (local.get $isCosh)
          (then
            (local.set $t (call $exp1_safe (local.get $ax)))
            (local.set $t (f32.mul (f32.const 0.5) (f32.add (local.get $t) (f32.div (f32.const 1.0) (local.get $t)))))
          )
          (else
            (local.set $t (f32x4.extract_lane 0 (call $expm14 (f32x4.splat (local.get $ax)))))
            (local.set $t (f32.mul (f32.const 0.5) (f32.add (local.get $t) (f32.div (local.get $t) (f32.add (local.get $t) (f32.const 1.0))))))
          )
        )
      )
    )
    (if (local.get $isCosh) (then (return (local.get $t))))
    (f32.copysign (local.get $t) (local.get $x))
  )

${guardedKernel({
  name: "cosh_f32",
  constants: { ...EXP_REDUCTION, ...LIMIT_87 },
  locals: ["k", "r", "e"],
  guard: absAtMost("x", "limit"),
  fast: {
    steps: setExp(`(f32x4.abs ${get("x")})`),
    value: mul(get("e2"), add(get("e"), div(get("one"), get("e")))),
  },
  safe: (x) => `(call $hyp1_safe ${x} (i32.const 1))`,
})}
  ;; sinh = (t + t / (t + 1)) / 2 with t = exp(|x|) - 1
${guardedKernel({
  name: "sinh_f32",
  constants: { ...EXPM1_CONSTANTS, ...SIGN_BIT, ...LIMIT_87 },
  locals: ["k", "r", "e", "t"],
  guard: absAtMost("x", "limit"),
  fast: {
    steps: setExpm1(`(f32x4.abs ${get("x")})`),
    value: orSign(mul(get("e2"), add(get("t"), div(get("t"), add(get("t"), get("one"))))), "x"),
  },
  safe: (x) => `(call $hyp1_safe ${x} (i32.const 0))`,
})}
${exp2F32()}
${signF32()}
${logicalU8()}
${transposeF32()}
${cbrtF32()}
${atan2F32()}
${where(4)}
${where(8)}
${rotateF64()}
${combineF64()}
${outerF64()}
${dotsF64()}
${symv4F64()}
${syr2F64()}
${reflect3F64()}
${trapezoids("f32")}
${trapezoids("f64")}

  ;; arange_f32: writes f32(start + i * step) for i = 0..n-1 using exact f64x2 arithmetic
  (func (export "arange_f32") (param $out i32) (param $start f64) (param $step f64) (param $n i32)
    (local $i i32) (local $end4 i32) (local $stV v128) (local $spV v128) (local $idx0 v128) (local $idx1 v128) (local $inc v128)
    (local $lo v128) (local $hi v128)
    (local.set $stV (f64x2.splat (local.get $start)))
    (local.set $spV (f64x2.splat (local.get $step)))
    (local.set $idx0 (v128.const f64x2 0.0 1.0))
    (local.set $idx1 (v128.const f64x2 2.0 3.0))
    (local.set $inc (f64x2.splat (f64.const 4.0)))
    (local.set $end4 (i32.and (local.get $n) (i32.const -4)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end4)))
        (local.set $lo (f32x4.demote_f64x2_zero (f64x2.add (local.get $stV) (f64x2.mul (local.get $idx0) (local.get $spV)))))
        (local.set $hi (f32x4.demote_f64x2_zero (f64x2.add (local.get $stV) (f64x2.mul (local.get $idx1) (local.get $spV)))))
        (v128.store (i32.add (local.get $out) (i32.shl (local.get $i) (i32.const 2)))
          (i8x16.shuffle 0 1 2 3 4 5 6 7 16 17 18 19 20 21 22 23 (local.get $lo) (local.get $hi)))
        (local.set $idx0 (f64x2.add (local.get $idx0) (local.get $inc)))
        (local.set $idx1 (f64x2.add (local.get $idx1) (local.get $inc)))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $l)
      )
    )
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $n)))
        (f32.store (i32.add (local.get $out) (i32.shl (local.get $i) (i32.const 2)))
          (f32.demote_f64 (f64.add (local.get $start) (f64.mul (f64.convert_i32_u (local.get $i)) (local.get $step)))))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $lt)
      )
    )
  )

  ;; cmp_f32: mode 0=eq, 1=neq, 2=gt, 3=ge, 4=lt, 5=le -> writes 0/1 bytes to out!
  (func (export "cmp_f32") (param $a i32) (param $b i32) (param $out i32) (param $n i32) (param $mode i32)
    (local $i i32) (local $end4 i32) (local $va v128) (local $vb v128) (local $m v128) (local $sa f32) (local $sb f32)
    (local.set $end4 (i32.and (local.get $n) (i32.const -4)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end4)))
        (local.set $va (v128.load (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 2)))))
        (local.set $vb (v128.load (i32.add (local.get $b) (i32.shl (local.get $i) (i32.const 2)))))
        (if (i32.eq (local.get $mode) (i32.const 0))
          (then (local.set $m (f32x4.eq (local.get $va) (local.get $vb))))
          (else (if (i32.eq (local.get $mode) (i32.const 1))
            (then (local.set $m (f32x4.ne (local.get $va) (local.get $vb))))
            (else (if (i32.eq (local.get $mode) (i32.const 2))
              (then (local.set $m (f32x4.gt (local.get $va) (local.get $vb))))
              (else (if (i32.eq (local.get $mode) (i32.const 3))
                (then (local.set $m (f32x4.ge (local.get $va) (local.get $vb))))
                (else (if (i32.eq (local.get $mode) (i32.const 4))
                  (then (local.set $m (f32x4.lt (local.get $va) (local.get $vb))))
                  (else (local.set $m (f32x4.le (local.get $va) (local.get $vb))))
                ))
              ))
            ))
          ))
        )
        (i32.store (i32.add (local.get $out) (local.get $i))
          (i32.and
            (i32x4.extract_lane 0 (i8x16.shuffle 0 4 8 12 0 0 0 0 0 0 0 0 0 0 0 0 (local.get $m) (local.get $m)))
            (i32.const 0x01010101)))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $l)
      )
    )
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $sa (f32.load (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 2)))))
        (local.set $sb (f32.load (i32.add (local.get $b) (i32.shl (local.get $i) (i32.const 2)))))
        (i32.store8 (i32.add (local.get $out) (local.get $i))
          (if (result i32) (i32.eq (local.get $mode) (i32.const 0))
            (then (f32.eq (local.get $sa) (local.get $sb)))
            (else (if (result i32) (i32.eq (local.get $mode) (i32.const 1))
              (then (f32.ne (local.get $sa) (local.get $sb)))
              (else (if (result i32) (i32.eq (local.get $mode) (i32.const 2))
                (then (f32.gt (local.get $sa) (local.get $sb)))
                (else (if (result i32) (i32.eq (local.get $mode) (i32.const 3))
                  (then (f32.ge (local.get $sa) (local.get $sb)))
                  (else (if (result i32) (i32.eq (local.get $mode) (i32.const 4))
                    (then (f32.lt (local.get $sa) (local.get $sb)))
                    (else (f32.le (local.get $sa) (local.get $sb)))
                  ))
                ))
              ))
            ))
          ))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $lt)
      )
    )
  )
)`;

const wabt = await wabtFactory();
const mod = wabt.parseWat("cpu_simd.wat", WAT, { simd: true });
const { buffer } = mod.toBinary({});
mod.destroy();

const b64 = Buffer.from(buffer).toString("base64");
console.log(`cpu_simd.wasm: ${buffer.length} bytes (${b64.length} base64 chars)`);

const out = `/**
 * GENERATED FILE. Do not edit by hand.
 *
 * Compact internal CPU WASM SIMD accelerator binary generated by
 * \`node scripts/build-cpu-simd.mjs\` (wabt).
 *
 * @module core/backend
 * @internal
 * @see {@link https://deepbox.dev/docs/core-config | Core configuration & execution}
 */

/** Compiled CPU WASM SIMD module binary (base64). */
export const CPU_SIMD_WASM_BASE64 = ${JSON.stringify(b64)};
`;

const here = dirname(fileURLToPath(import.meta.url));
const target = join(here, "..", "src", "core", "backend", "cpu_simd_wasm.generated.ts");
writeFileSync(target, out);
console.log(`wrote ${target}`);
