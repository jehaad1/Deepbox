import { describe, expect, it } from "vitest";
import { simdSumF64 } from "../../src/core/backend/cpu_simd";
import {
  cos,
  expm1,
  log1p,
  log2,
  log10,
  maximum,
  mean,
  minimum,
  sin,
  sinh,
  sum,
  type Tensor,
  tanh,
  tensor,
} from "../../src/ndarray";

// Regression tests for results that the SIMD kernels of 1.7.0 got wrong. Expected values come
// from exact arithmetic or from the float64 Math functions, not from the TypeScript fallback.

const n = 2048;
const fill = (fn: (i: number) => number): Tensor =>
  tensor(Float32Array.from({ length: n }, (_, i) => fn(i)));
const numbers = (t: Tensor): number[] => Array.from(t.data as Float32Array);

/** Largest relative error of a float32 result against a float64 reference. */
function relativeError(t: Tensor, x: Float32Array, reference: (v: number) => number): number {
  const got = t.data as Float32Array;
  let worst = 0;
  for (let i = 0; i < x.length; i++) {
    const want = reference(x[i] as number);
    if (want === 0) continue;
    worst = Math.max(worst, Math.abs((got[i] as number) - want) / Math.abs(want));
  }
  return worst;
}

describe("SIMD kernel regressions", () => {
  it("maximum and minimum compare both float32 operands at every size", () => {
    for (const size of [1023, 1024, 1025, 1030, 4096]) {
      const a = Float32Array.from({ length: size }, (_, i) => i % 7);
      const b = Float32Array.from({ length: size }, (_, i) => (i * 3) % 5);
      expect(numbers(maximum(tensor(a), tensor(b)))).toEqual(
        Array.from(a, (v, i) => Math.max(v, b[i] as number))
      );
      expect(numbers(minimum(tensor(a), tensor(b)))).toEqual(
        Array.from(a, (v, i) => Math.min(v, b[i] as number))
      );
    }
  });

  it("sin and cos keep full precision near multiples of pi / 2 up to |x| = 8192", () => {
    const x = Float32Array.from({ length: n }, (_, i) => (i + 1) * (Math.PI / 2));
    expect(relativeError(sin(tensor(x)), x, Math.sin)).toBeLessThan(2.5e-7);
    expect(relativeError(cos(tensor(x)), x, Math.cos)).toBeLessThan(2.5e-7);
    const wide = Float32Array.from({ length: 50_000 }, (_, i) => (i - 25_000) * 0.3276);
    expect(relativeError(sin(tensor(wide)), wide, Math.sin)).toBeLessThan(2.5e-7);
    expect(relativeError(cos(tensor(wide)), wide, Math.cos)).toBeLessThan(2.5e-7);
  });

  it("log1p, expm1, sinh and tanh keep full precision for small arguments", () => {
    const x = Float32Array.from({ length: 20_001 }, (_, i) => (i - 10_000) * 5e-5);
    const t = tensor(x);
    expect(relativeError(log1p(t), x, Math.log1p)).toBeLessThan(3e-7);
    expect(relativeError(expm1(t), x, Math.expm1)).toBeLessThan(3e-7);
    expect(relativeError(sinh(t), x, Math.sinh)).toBeLessThan(3e-7);
    expect(relativeError(tanh(t), x, Math.tanh)).toBeLessThan(4e-7);
    const large = Float32Array.from({ length: n }, (_, i) => 86 + i / 700);
    expect(relativeError(sinh(tensor(large)), large, Math.sinh)).toBeLessThan(6e-7);
  });

  it("keeps the sign of zero in odd functions, sum and mean", () => {
    const zeros = fill((i) => (i % 2 === 0 ? 0 : -0));
    for (const op of [sin, tanh, sinh, expm1, log1p]) {
      expect(numbers(op(zeros)).every((v, i) => Object.is(v, i % 2 === 0 ? 0 : -0))).toBe(true);
    }
    const negative = fill(() => -0);
    // NumPy: np.sum(np.full(2048, -0.0, "f4")) is -0.0
    expect(Object.is(sum(negative).item(), -0)).toBe(true);
    expect(Object.is(mean(negative).item(), -0)).toBe(true);
    expect(Object.is(sum(zeros).item(), 0)).toBe(true);
    expect(Object.is(simdSumF64(new Float64Array(0)), 0)).toBe(true);
  });

  it("log2 of a power of two and log10 of a power of ten are integers", () => {
    const twos = Array.from({ length: 277 }, (_, i) => i - 149);
    expect(numbers(log2(tensor(Float32Array.from(twos, (e) => 2 ** e))))).toEqual(twos);
    const tens = Array.from({ length: 280 }, (_, i) => i % 39);
    expect(numbers(log10(tensor(Float32Array.from(tens, (e) => 10 ** e))))).toEqual(tens);
  });
});
