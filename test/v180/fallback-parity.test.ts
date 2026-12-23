import { describe, expect, it } from "vitest";
import {
  isCpuSimdAvailable,
  simdSumF32,
  withCpuSimdDisabled,
} from "../../src/core/backend/cpu_simd";
import { makeLowRankMatrix, makeSPDMatrix } from "../../src/datasets";
import { cholesky, det, expm, inv, lu, norm, solve } from "../../src/linalg";
import { pairwiseCosine, pairwiseEuclidean } from "../../src/metrics";
import * as nd from "../../src/ndarray";
import { GradTensor, slice, type Tensor, tensor, transpose } from "../../src/ndarray";
import { Linear } from "../../src/nn";
import { lognormal, rayleigh, setSeed, weibull } from "../../src/random";
import { mean as statsMean } from "../../src/stats";

// Every kernel in src/core/backend/cpu_simd.ts has a TypeScript fallback. These tests run the
// public operations both ways. Operations that IEEE 754 rounds exactly must agree bit for bit,
// including the sign of zero. The others state the tolerance they are held to and why.

type FloatDType = "float32" | "float64";
type Unary = (t: Tensor) => Tensor;
type Binary = (a: Tensor, b: Tensor) => Tensor;

const FLOATS: readonly FloatDType[] = ["float32", "float64"];
const SPECIALS = [
  0,
  -0,
  Number.NaN,
  Number.POSITIVE_INFINITY,
  Number.NEGATIVE_INFINITY,
  1e-45,
  -1e-45,
  1e-40,
  -1e-40,
  3.4e38,
  -3.4e38,
  0.5,
  -0.5,
  1.5,
  2.5,
  16777215.5,
  1,
  -1,
];

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s / 2 ** 32) * 2 - 1;
  };
}

/** `n` values in `(-scale, scale)`, with special values mixed in when asked. */
function values(n: number, seed: number, scale = 100, specials = false): number[] {
  const rng = makeRng(seed);
  return Array.from({ length: n }, () => {
    const v = rng() * scale;
    if (!specials || Math.abs(rng()) > 0.3) return v;
    return SPECIALS[Math.floor(Math.abs(rng()) * SPECIALS.length)] ?? 0;
  });
}

function matrix(rows: number, cols: number, seed: number, dtype: FloatDType, scale = 1): Tensor {
  return tensor(values(rows * cols, seed, scale), { dtype }).reshape([rows, cols]);
}

/** Sizes on both sides of a dispatch threshold that also cover every SIMD tail length. */
function sizesAround(threshold: number): number[] {
  const sizes = [threshold - 1];
  for (let extra = 0; extra <= 17; extra++) sizes.push(threshold + extra);
  return sizes;
}

/** The same `n` values as a contiguous, offset, strided and transposed tensor. */
function layouts(data: number[], dtype: FloatDType): [string, Tensor][] {
  const n = data.length;
  const padded = [7, 7, 7, ...data];
  const doubled = data.flatMap((v) => [v, 9]);
  const out: [string, Tensor][] = [
    ["contiguous", tensor(data, { dtype })],
    ["offset", slice(tensor(padded, { dtype }), { start: 3 })],
    ["strided", slice(tensor(doubled, { dtype }), { start: 0, end: 2 * n, step: 2 })],
  ];
  if (n % 2 === 0) {
    out.push(["transposed", transpose(tensor(data, { dtype }).reshape([2, n / 2]))]);
  }
  return out;
}

function toNumbers(t: Tensor): number[] {
  const flat = t.toArray() as unknown;
  const list = Array.isArray(flat) ? (flat.flat(4) as unknown[]) : [flat];
  return list.map((v) => Number(v));
}

/** Index and values of the first difference that `same` rejects, or null. */
function firstDifference(
  fn: () => Tensor,
  same: (simd: number, ts: number, i: number) => boolean
): string | null {
  const a = fn();
  const b = withCpuSimdDisabled(fn);
  expect(a.shape).toEqual(b.shape);
  expect(a.dtype).toBe(b.dtype);
  const x = toNumbers(a);
  const y = toNumbers(b);
  for (let i = 0; i < y.length; i++) {
    const s = x[i] as number;
    const t = y[i] as number;
    if (!Object.is(s, t) && !same(s, t, i)) return `[${i}] simd ${s}, ts ${t}`;
  }
  return null;
}

function expectIdentical(label: string, fn: () => Tensor): void {
  expect(
    firstDifference(fn, () => false),
    label
  ).toBeNull();
}

function expectWithin(label: string, fn: () => Tensor, tolerance: (i: number) => number): void {
  expect(
    firstDifference(fn, (s, t, i) => Math.abs(s - t) <= tolerance(i)),
    label
  ).toBeNull();
}

const f32 = new Float32Array(1);
const f32Bits = new Int32Array(f32.buffer);

/** Position of a float32 on the ordered number line, so that differences count ULPs. */
function ordinal(x: number): number {
  f32[0] = x;
  const bits = f32Bits[0] as number;
  return bits < 0 ? -(bits & 0x7fffffff) : bits;
}

function ulps(a: number, b: number): number {
  if (Number.isNaN(a) || Number.isNaN(b)) return Number.POSITIVE_INFINITY;
  return Math.abs(ordinal(a) - ordinal(b));
}

/** Both signs of every `stride`-th float32 magnitude from 0 up to `limit`. */
function float32Sweep(limit: number, stride: number): Float32Array {
  const top = ordinal(limit);
  const half = Math.floor(top / stride) + 1;
  const bits = new Int32Array(2 * half);
  for (let i = 0; i < half; i++) {
    bits[2 * i] = i * stride;
    bits[2 * i + 1] = (i * stride) | 0x80000000;
  }
  return new Float32Array(bits.buffer);
}

describe("SIMD and TypeScript paths agree", () => {
  it("switches SIMD off only inside the callback, also when it throws", () => {
    expect(isCpuSimdAvailable()).toBe(true);
    expect(withCpuSimdDisabled(() => isCpuSimdAvailable())).toBe(false);
    expect(withCpuSimdDisabled(() => simdSumF32(new Float32Array(4)))).toBeNull();
    expect(() =>
      withCpuSimdDisabled(() => {
        throw new RangeError("stop");
      })
    ).toThrow(RangeError);
    expect(isCpuSimdAvailable()).toBe(true);
  });

  it("is not reachable from the public entry points", async () => {
    const core = await import("../../src/core/index");
    const backend = await import("../../src/core/backend/index");
    expect(Object.keys(core)).not.toContain("withCpuSimdDisabled");
    expect(Object.keys(backend)).not.toContain("withCpuSimdDisabled");
  });

  const exactUnary: [string, number, Unary][] = [
    ["neg", 256, nd.neg],
    ["abs", 256, nd.abs],
    ["reciprocal", 256, nd.reciprocal],
    ["square", 256, nd.square],
    ["sqrt", 256, nd.sqrt],
    ["floor", 512, nd.floor],
    ["ceil", 512, nd.ceil],
    ["trunc", 512, nd.trunc],
    ["round", 128, (t) => nd.round(t)],
    ["relu", 256, nd.relu],
    ["relu6", 256, nd.relu6],
    ["clip", 1024, (t) => nd.clip(t, -0.1, 33.3)],
    ["clip low", 1024, (t) => nd.clip(t, 0)],
    ["clip NaN", 1024, (t) => nd.clip(t, Number.NaN, 2)],
    ["isnan", 256, nd.isnan],
    ["isinf", 256, nd.isinf],
    ["isfinite", 256, nd.isfinite],
  ];
  it.each(exactUnary)("%s is bit-identical", (name, threshold, op) => {
    for (const dtype of FLOATS) {
      for (const n of [0, 1, ...sizesAround(threshold)]) {
        for (const [layout, t] of layouts(values(n, n + 1, 100, true), dtype)) {
          expectIdentical(`${name} ${dtype} ${layout} n=${n}`, () => op(t));
        }
      }
    }
  });

  const exactBinary: [string, number, Binary][] = [
    ["add", 256, nd.add],
    ["sub", 256, nd.sub],
    ["mul", 256, nd.mul],
    ["div", 256, nd.div],
    ["maximum", 1024, nd.maximum],
    ["minimum", 1024, nd.minimum],
    ["equal", 256, nd.equal],
    ["notEqual", 256, nd.notEqual],
    ["greater", 256, nd.greater],
    ["greaterEqual", 256, nd.greaterEqual],
    ["less", 256, nd.less],
    ["lessEqual", 256, nd.lessEqual],
  ];
  it.each(exactBinary)("%s is bit-identical", (name, threshold, op) => {
    for (const dtype of FLOATS) {
      for (const n of [0, 1, ...sizesAround(threshold)]) {
        const left = layouts(values(n, n + 1, 100, true), dtype);
        const right = layouts(values(n, n + 2, 100, true), dtype);
        left.forEach(([layout, a], i) => {
          const b = (right[i] as [string, Tensor])[1];
          expectIdentical(`${name} ${dtype} ${layout} n=${n}`, () => op(a, b));
          expectIdentical(`${name} ${dtype} ${layout} n=${n} with itself`, () => op(a, a));
        });
      }
    }
  });

  it("max, min and arange are bit-identical", () => {
    for (const dtype of FLOATS) {
      for (const n of [1, ...sizesAround(512)]) {
        for (const specials of [false, true]) {
          for (const [layout, t] of layouts(values(n, n, 100, specials), dtype)) {
            expectIdentical(`max ${dtype} ${layout} n=${n}`, () => nd.max(t));
            expectIdentical(`min ${dtype} ${layout} n=${n}`, () => nd.min(t));
          }
        }
        const zeros = tensor(
          Array.from({ length: n }, (_, i) => (i === n >> 1 ? 0 : -0)),
          { dtype }
        );
        expectIdentical(`max of zeros ${n}`, () => nd.max(zeros));
        expectIdentical(`min of zeros ${n}`, () => nd.min(zeros));
      }
      for (const n of [0, 1, ...sizesAround(256)]) {
        expectIdentical(`arange ${n}`, () => nd.arange(0.1, 0.1 + n * 0.3, 0.3, { dtype }));
        expectIdentical(`arange down ${n}`, () => nd.arange(-0, -n, -1, { dtype }));
      }
    }
  });

  // Units in the last place of float32 between the float32 polynomial kernels and the rounded
  // float64 `Math` functions. The limits are the largest difference seen in a scan of every 101st
  // float32 (every 9th for sin, cos and log1p). sinh and cosh square a rounded exponential near
  // the overflow limit, which doubles its error.
  const approximate: [string, number, number, Unary][] = [
    ["exp", 3, Number.MAX_VALUE, nd.exp],
    ["expm1", 3, Number.MAX_VALUE, nd.expm1],
    ["exp2", 1, Number.MAX_VALUE, nd.exp2],
    ["atan", 2, Number.MAX_VALUE, nd.atan],
    ["log", 3, Number.MAX_VALUE, nd.log],
    ["log2", 4, Number.MAX_VALUE, nd.log2],
    ["log10", 4, Number.MAX_VALUE, nd.log10],
    ["log1p", 3, Number.MAX_VALUE, nd.log1p],
    ["sin", 2, 8192, nd.sin],
    ["cos", 2, 8192, nd.cos],
    ["sinh", 5, Number.MAX_VALUE, nd.sinh],
    ["cosh", 5, Number.MAX_VALUE, nd.cosh],
    ["tanh", 4, Number.MAX_VALUE, nd.tanh],
    ["sigmoid", 4, Number.MAX_VALUE, nd.sigmoid],
    ["rsqrt", 1, Number.MAX_VALUE, nd.rsqrt],
  ];
  it.each(approximate)("%s agrees within %i ULP over float32", (name, limit, range, op) => {
    const sweep = tensor(float32Sweep(Math.min(range, 3.4028234663852886e38), 65_521), {
      dtype: "float32",
    });
    const dense = tensor(Float32Array.from({ length: 60_001 }, (_, i) => (i - 30_000) / 2_999));
    const special = tensor(values(600, 5, 10, true), { dtype: "float32" });
    for (const t of [sweep, dense, special]) {
      expect(
        firstDifference(
          () => op(t),
          (s, r) => ulps(s, r) <= limit
        ),
        name
      ).toBeNull();
    }
  });

  it.each(approximate)("%s agrees at every tail length and layout", (name, limit, _range, op) => {
    for (const n of [0, 1, ...sizesAround(128), ...sizesAround(256)]) {
      for (const [layout, t] of layouts(values(n, n, 9), "float32")) {
        expect(
          firstDifference(
            () => op(t),
            (s, r) => ulps(s, r) <= limit
          ),
          `${name} ${layout} n=${n}`
        ).toBeNull();
      }
    }
    const f64 = tensor(values(700, 3, 9, true), { dtype: "float64" });
    expectIdentical(`${name} float64`, () => op(f64));
  });

  it("exp2 is exact for whole numbers and keeps the results of the special values", () => {
    const whole = Array.from({ length: 300 }, (_, i) => i - 160);
    const special = [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, 0, -0, 1e-45];
    const x = tensor([...whole, ...special], { dtype: "float32" });
    expectIdentical("exp2", () => nd.exp2(x));
  });

  it("atan2 agrees within 2 ULP for every quadrant, scale, layout and scalar operand", () => {
    const close = (label: string, op: () => Tensor): void => {
      expect(
        firstDifference(op, (s, r) => ulps(s, r) <= 2 && Object.is(Math.sign(s), Math.sign(r))),
        label
      ).toBeNull();
    };
    for (const n of [0, 1, ...sizesAround(128)]) {
      const left = layouts(values(n, n, 9, true), "float32");
      const right = layouts(values(n, n + 5, 9, true), "float32");
      left.forEach(([layout, y], i) => {
        const x = (right[i] as [string, Tensor])[1];
        close(`${layout} n=${n}`, () => nd.atan2(y, x));
        for (const v of [0, -0, 2, -3e38, Number.POSITIVE_INFINITY, Number.NaN]) {
          const scalar = tensor(v, { dtype: "float32" });
          close(`${layout} n=${n} over ${v}`, () => nd.atan2(y, scalar));
          close(`${v} over ${layout} n=${n}`, () => nd.atan2(scalar, x));
        }
      });
    }
    // Every pair of special values, then ratios from 0 to infinity at every magnitude.
    const pairs = SPECIALS.flatMap((y) => SPECIALS.map((x) => [y, x] as const));
    const specials = [0, 1].map((k) => tensor(pairs.map((q) => q[k] as number)));
    expect(specials[0]?.dtype).toBe("float32");
    close("special pairs", () => nd.atan2(specials[0] as Tensor, specials[1] as Tensor));
    const rng = makeRng(8);
    const x = Float32Array.from({ length: 40_000 }, () => rng() * 2 ** (rng() * 148));
    const y = x.map((v) => v * rng() * 2 ** (rng() * 6));
    close("magnitudes", () => nd.atan2(tensor(y), tensor(x)));
    const f64 = tensor(values(700, 3, 9, true), { dtype: "float64" });
    expectIdentical("atan2 float64", () => nd.atan2(f64, nd.neg(f64)));
  });

  it("nanmax and nanmin are bit-identical", () => {
    for (const dtype of FLOATS) {
      for (const n of [1, ...sizesAround(128)]) {
        const zeros = Array.from({ length: n }, (_, i) => (i === n >> 1 ? 0 : -0));
        const inputs: [string, number[]][] = [
          ["values", values(n, n, 100)],
          ["special values", values(n, n, 100, true)],
          ["one value", zeros.map((_, i) => (i === n - 1 ? -3 : Number.NaN))],
          ["NaN", zeros.map(() => Number.NaN)],
          ["-Infinity and NaN", zeros.map((_, i) => (i === 2 ? Number.NEGATIVE_INFINITY : NaN))],
          ["Infinity and NaN", zeros.map((_, i) => (i === 2 ? Number.POSITIVE_INFINITY : NaN))],
          ["-0 first", zeros],
          ["0 first", zeros.map((v) => -v)],
        ];
        for (const [name, data] of inputs) {
          for (const [layout, t] of layouts(data, dtype)) {
            expectIdentical(`nanmax ${dtype} ${layout} n=${n} ${name}`, () => nd.nanmax(t));
            expectIdentical(`nanmin ${dtype} ${layout} n=${n} ${name}`, () => nd.nanmin(t));
          }
        }
      }
      const m = matrix(5, 300, 4, dtype, 100);
      for (const axis of [0, 1]) {
        expectIdentical(`nanmax axis ${axis}`, () => nd.nanmax(m, axis));
        expectIdentical(`nanmin axis ${axis}`, () => nd.nanmin(m, axis, true));
      }
    }
  });

  it("where is bit-identical", () => {
    for (const dtype of ["float16", "float32", "float64", "int32"] as const) {
      for (const n of [0, 1, ...sizesAround(256)]) {
        const special = dtype !== "int32";
        const x = values(n, n, 100, special).map((v) => (special ? v : Math.trunc(v * 1e7)));
        const y = values(n, n + 1, 100, special).map((v) => (special ? v : Math.trunc(v * 1e7)));
        const flags = values(n, n + 2, 1).map((v) => (v > 0 ? 1 : 0));
        const at = (data: number[], type: typeof dtype | "bool") => [
          tensor(data, { dtype: type }),
          slice(tensor([1, 1, 1, ...data], { dtype: type }), { start: 3 }),
          slice(
            tensor(
              data.flatMap((v) => [v, 1]),
              { dtype: type }
            ),
            { start: 0, step: 2 }
          ),
        ];
        const [conditions, xs, ys] = [at(flags, "bool"), at(x, dtype), at(y, dtype)];
        conditions.forEach((condition, i) => {
          const pick = () => nd.where(condition, xs[i] as Tensor, ys[i] as Tensor);
          expectIdentical(`${dtype} n=${n} layout ${i}`, pick);
          if (dtype === "int32") {
            const expected = flags.map((flag, k) => (flag === 1 ? x[k] : y[k]));
            expect(toNumbers(pick())).toEqual(expected);
          }
        });
      }
      const wide = tensor(
        values(900, 1, 1).map((v) => (v > 0 ? 1 : 0)),
        { dtype: "bool" }
      );
      const scalar = tensor(7, { dtype });
      const column = tensor(values(30, 2, 50).map(Math.trunc), { dtype }).reshape([30, 1]);
      expectIdentical(`${dtype} broadcast`, () => nd.where(wide.reshape([30, 30]), column, scalar));
    }
  });

  it("diff is bit-identical along every axis", () => {
    for (const dtype of ["float16", "float32", "float64"] as const) {
      for (const n of [0, 1, 2, ...sizesAround(257)]) {
        const data = values(n, n, 100, true);
        const plain = tensor(data, { dtype });
        const offset = slice(tensor([1, 2, 3, ...data], { dtype }), { start: 3 });
        const strided = slice(
          tensor(
            data.flatMap((v) => [v, 1]),
            { dtype }
          ),
          { start: 0, step: 2 }
        );
        for (const t of [plain, offset, strided]) {
          expectIdentical(`${dtype} n=${n}`, () => nd.diff(t));
          expectIdentical(`${dtype} n=${n} order 3`, () => nd.diff(t, 3));
        }
      }
      const cube = tensor(values(5 * 37 * 11, 6, 100, true), { dtype }).reshape([5, 37, 11]);
      for (const t of [cube, transpose(cube), slice(cube, { start: 1 })]) {
        for (const axis of [0, 1, 2]) {
          expectIdentical(`${dtype} axis ${axis}`, () => nd.diff(t, 1, axis));
        }
      }
    }
  });

  it("trapz keeps the accuracy of compensated summation", () => {
    const integral = (y: Tensor, x?: Tensor, dx?: number): Tensor =>
      tensor(nd.trapz(y, x, dx), { dtype: "float64" });
    for (const dtype of FLOATS) {
      for (const n of [0, 1, 2, ...sizesAround(193), 4099]) {
        const ys = layouts(values(n, n, 100), dtype);
        const steps = values(n, n + 1, 1).map(Math.abs);
        let at = 0;
        const xs = layouts(
          steps.map((step) => {
            at += step;
            return at;
          }),
          dtype
        );
        ys.forEach(([layout, y], i) => {
          if (y.ndim !== 1) return;
          const x = (xs[i] as [string, Tensor])[1];
          expectIdentical(`${dtype} ${layout} n=${n}`, () => integral(y));
          expectIdentical(`${dtype} ${layout} n=${n} dx`, () => integral(y, undefined, 0.3));
          expectIdentical(`${dtype} ${layout} n=${n} x`, () => integral(y, x));
        });
      }
      // Whole numbers that cancel: an ordinary float64 sum loses the small terms.
      const large = values(500, 3, 1).map((v) => Math.trunc(v * 2 ** 20) * 2 ** 40);
      const y = tensor([...large, 3, ...large.map((v) => -v).reverse(), 0], { dtype });
      const x = tensor(
        Array.from({ length: y.size }, (_, i) => i),
        { dtype }
      );
      const first = Number(y.at(0));
      expect(nd.trapz(y)).toBe(3 - first / 2);
      expect(nd.trapz(y, x)).toBe(3 - first / 2);
      for (const v of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, -0]) {
        for (const at of [0, 100, 299]) {
          const data = values(300, 5, 10);
          data[at] = v;
          expectIdentical(`${v} at ${at}`, () => integral(tensor(data, { dtype })));
          data[200] = Number.NEGATIVE_INFINITY;
          expectIdentical(`${v} at ${at}, -Infinity`, () => integral(tensor(data, { dtype })));
        }
      }
    }
  });

  it("swish, mish and gelu agree to the rounding of their sigmoid argument", () => {
    const x = Float32Array.from({ length: 40_001 }, (_, i) => (i - 20_000) / 180);
    const t = tensor(x);
    // Below about -103 the exponential underflows to 0 before it is multiplied by x, so the
    // difference is at most |x| times half the smallest float32.
    const tiny = 1e-43;
    const near = (limit: (v: number) => number) => (s: number, r: number, i: number) =>
      ulps(s, r) <= limit(x[i] as number) || Math.abs(s - r) <= tiny;
    expect(
      firstDifference(
        () => nd.swish(t),
        near(() => 5)
      )
    ).toBeNull();
    expect(
      firstDifference(
        () => nd.mish(t),
        near(() => 5)
      )
    ).toBeNull();
    // gelu rounds u = 2 sqrt(2 / pi) (x + 0.044715 x^3) to float32 before the exponential, which
    // turns half an ULP of u into |u| / 2 to |u| ULPs of exp(u).
    const u = (v: number): number => Math.abs(1.5957691216057308 * (v + 0.044715 * v ** 3));
    expect(
      firstDifference(
        () => nd.gelu(t),
        near((v) => 5 + u(v))
      )
    ).toBeNull();
    const special = tensor([...SPECIALS, ...values(200, 1, 5)], { dtype: "float32" });
    for (const op of [nd.swish, nd.mish, (v: Tensor) => nd.gelu(v)]) {
      expect(
        firstDifference(
          () => op(special),
          (s, r) => ulps(s, r) <= 12 || Math.abs(s - r) <= tiny
        )
      ).toBeNull();
    }
  });

  it("sum, mean, std and variance agree to the rounding of a float64 accumulation", () => {
    for (const dtype of FLOATS) {
      for (const n of [1, 2, ...sizesAround(512), 4099]) {
        const data = values(n, n, 100);
        const total = data.reduce((s, v) => s + Math.abs(v), 0);
        for (const [layout, t] of layouts(data, dtype)) {
          const label = `${dtype} ${layout} n=${n}`;
          // Both paths accumulate in float64 and round once to float32, so they differ by at most
          // one float32 rounding of the result plus n float64 roundings of the absolute sum.
          const tol = n * 2 ** -53 * total + (dtype === "float32" ? 2 ** -23 * total : 0);
          expectWithin(
            `sum ${label}`,
            () => nd.sum(t),
            () => tol
          );
          expectWithin(
            `mean ${label}`,
            () => nd.mean(t),
            () => tol / n
          );
          expectWithin(
            `stats mean ${label}`,
            () => statsMean(t),
            () => tol / n
          );
          expectWithin(
            `std ${label}`,
            () => nd.std(t),
            () => 2e-5
          );
          expectWithin(
            `variance ${label}`,
            () => nd.variance(t),
            () => 1e-3
          );
          expectWithin(
            `norm ${label}`,
            () => tensor(Number(norm(t)), { dtype: "float64" }),
            () => n * 2 ** -52 * total
          );
        }
      }
      for (const v of [0, -0, Number.POSITIVE_INFINITY, Number.NaN]) {
        const t = tensor(new Array<number>(700).fill(v), { dtype });
        for (const op of [nd.sum, nd.mean, nd.max, nd.min, statsMean]) {
          expectIdentical(`constant ${v} ${dtype}`, () => op(t));
        }
      }
    }
  });
});

describe("SIMD and TypeScript matrix paths agree", () => {
  const shapes: [number, number, number][] = [
    [10, 10, 10],
    [8, 16, 8],
    [16, 16, 8],
    [13, 17, 9],
    [21, 34, 27],
    [1, 1100, 1],
    [1, 64, 33],
    [70, 33, 1],
    [3, 700, 2],
    [2, 1, 1030],
  ];

  /** Elementwise error bound `gamma * |A| |B|` of any order of summation. */
  function productBound(a: Tensor, b: Tensor, gamma: number): (i: number) => number {
    const abs = toNumbers(
      withCpuSimdDisabled(() => nd.dot(nd.abs(a).astype("float64"), nd.abs(b).astype("float64")))
    );
    return (i) => gamma * (abs[i] as number);
  }

  it("dot agrees within the summation error bound for every layout", () => {
    for (const dtype of FLOATS) {
      for (const [m, k, n] of shapes) {
        const forms = (rows: number, cols: number, seed: number): [string, Tensor][] => [
          ["N", matrix(rows, cols, seed, dtype)],
          ["T", transpose(matrix(cols, rows, seed, dtype))],
          ["offset", slice(matrix(rows + 1, cols, seed, dtype), { start: 1 })],
          [
            "strided",
            slice(
              matrix(rows, 2 * cols, seed, dtype),
              { start: 0 },
              {
                start: 0,
                end: 2 * cols,
                step: 2,
              }
            ),
          ],
        ];
        // float32 kernels accumulate k rounded products in float32, float64 kernels in float64.
        const gamma = (k + 1) * (dtype === "float32" ? 2 ** -23 : 2 ** -52);
        for (const [fa, a] of forms(m, k, 3)) {
          for (const [fb, b] of forms(k, n, 4)) {
            const label = `${dtype} ${m}x${k}x${n} ${fa}${fb}`;
            expectWithin(label, () => nd.dot(a, b), productBound(a, b, gamma));
          }
        }
      }
      const batchA = tensor(values(3 * 12 * 11, 1, 1), { dtype }).reshape([3, 12, 11]);
      const batchB = tensor(values(3 * 11 * 12, 2, 1), { dtype }).reshape([3, 11, 12]);
      expectWithin(
        `batched ${dtype}`,
        () => nd.dot(batchA, batchB),
        () => 1e-5
      );
    }
  });

  it("dot gives the same NaN, infinities and zeros", () => {
    for (const dtype of FLOATS) {
      const data = values(400, 8, 1);
      SPECIALS.forEach((v, i) => {
        data[i * 21] = v;
      });
      const a = tensor(data, { dtype }).reshape([20, 20]);
      const b = matrix(20, 20, 9, dtype);
      const negZero = nd.full([20, 20], -0, { dtype });
      for (const [x, y] of [
        [a, b],
        [b, a],
        [a, transpose(b)],
        [transpose(a), b],
      ] as [Tensor, Tensor][]) {
        const shape = (): Tensor => {
          const r = nd.dot(x, y);
          return nd.where(nd.isfinite(r), nd.zeros(r.shape, { dtype }), r);
        };
        expectIdentical(`non-finite pattern ${dtype}`, shape);
        expectIdentical(`zeros ${dtype}`, () => nd.dot(negZero, y === a ? b : y));
      }
    }
  });

  it("Linear forward and backward agree within the summation error bound", () => {
    for (const dtype of FLOATS) {
      const layer = new Linear(17, 13, { dtype });
      const x = matrix(11, 17, 5, dtype);
      const tol = dtype === "float32" ? 2e-5 : 1e-13;
      expectWithin(
        `forward ${dtype}`,
        () => layer.forward(x) as Tensor,
        () => tol
      );
      const grads = (): Tensor[] => {
        layer.zeroGrad();
        const input = GradTensor.fromTensor(x, { requiresGrad: true });
        (layer.forward(input) as GradTensor).square().sum().backward();
        const all = [input.grad];
        for (const p of layer.parameters()) all.push(p.grad);
        return all.map((g) => g as Tensor);
      };
      const simd = grads();
      const ts = withCpuSimdDisabled(grads);
      expect(simd).toHaveLength(3);
      simd.forEach((g, i) => {
        const reference = ts[i] as Tensor;
        const r = toNumbers(reference);
        const scale = Math.max(...r.map(Math.abs));
        toNumbers(g).forEach((v, j) => {
          expect(Math.abs(v - (r[j] as number))).toBeLessThanOrEqual(tol * scale);
        });
      });
    }
  });

  it("factorizations and solvers agree within a multiple of n * eps", () => {
    for (const n of [1, 15, 16, 17, 18, 19, 33]) {
      // Diagonally dominant, so the condition number is small and forward errors stay near eps.
      const a = nd.add(
        matrix(n, n, n, "float64"),
        nd.mulScalar(nd.eye(n, { dtype: "float64" }), n)
      );
      const spd = nd.dot(a, transpose(a));
      const b = matrix(n, 3, n + 1, "float64");
      const v = tensor(values(n, 2, 1), { dtype: "float64" });
      const tol = 16 * n * 2 ** -52;
      const close = (label: string, fn: () => Tensor): void => {
        const scale = Math.max(...toNumbers(fn()).map(Math.abs));
        expectWithin(`${label} n=${n}`, fn, () => tol * scale);
      };
      close("inv", () => inv(a));
      close("solve matrix", () => solve(a, b));
      close("solve vector", () => solve(a, v));
      close("det", () => tensor(Number(det(a)), { dtype: "float64" }));
      close("cholesky", () => cholesky(spd));
      close("expm", () => expm(matrix(n, n, 4, "float64", 1 / n)));
      for (const part of [0, 1, 2]) close(`lu[${part}]`, () => lu(a)[part] as Tensor);
      const permuted = tensor(toNumbers(a).reverse(), { dtype: "float64" }).reshape([n, n]);
      close("inv with pivoting", () => inv(permuted));
      const singular = nd.ones([n, n], { dtype: "float64" });
      if (n > 1) {
        for (const fn of [() => inv(singular), () => solve(singular, b)]) {
          expect(fn).toThrow("Matrix is singular");
          expect(() => withCpuSimdDisabled(fn)).toThrow("Matrix is singular");
        }
        for (const part of [0, 1, 2])
          close(`lu singular[${part}]`, () => lu(singular)[part] as Tensor);
        const indefinite = nd.mulScalar(spd, -1);
        const message = "leading minor of order 1 is not positive";
        expect(() => cholesky(indefinite)).toThrow(message);
        expect(() => withCpuSimdDisabled(() => cholesky(indefinite))).toThrow(message);
      }
    }
  });

  it("pairwise distances agree to 1e-12 and stay symmetric", () => {
    const x = matrix(41, 9, 1, "float64");
    const y = matrix(30, 9, 2, "float64");
    for (const fn of [pairwiseEuclidean, pairwiseCosine]) {
      expectWithin(
        fn.name,
        () => fn(x),
        () => 1e-12
      );
      expectWithin(
        `${fn.name} with Y`,
        () => fn(x, y),
        () => 1e-12
      );
      const d = fn(x);
      expect(transpose(d).toArray()).toEqual(d.toArray());
    }
  });

  it("random float32 draws agree to float32 rounding for the same seed", () => {
    const draws: [string, number, () => Tensor][] = [
      ["lognormal", 1e-6, () => lognormal(0.3, 1.2, [1000])],
      ["weibull", 1e-6, () => weibull(1.5, 2, [1000])],
      ["weibull k=1", 1e-6, () => weibull(1, 2, [1000])],
      ["rayleigh", 1e-6, () => rayleigh(2, [1000])],
    ];
    for (const [name, rel, draw] of draws) {
      const seeded = (): Tensor => {
        setSeed(7);
        return draw();
      };
      const reference = toNumbers(withCpuSimdDisabled(seeded));
      expectWithin(name, seeded, (i) => rel * Math.abs(reference[i] as number));
    }
  });

  it("seeded matrix generators agree to float64 rounding", () => {
    for (const n of [5, 15, 16, 20, 40]) {
      expectWithin(
        `makeSPDMatrix ${n}`,
        () => makeSPDMatrix({ nDim: n, randomState: 3 }),
        () => 1e-13
      );
      expectWithin(
        `makeLowRankMatrix ${n}`,
        () => makeLowRankMatrix({ nSamples: 50, nFeatures: n, effectiveRank: 5, randomState: 3 }),
        () => 1e-13
      );
    }
  });
});
