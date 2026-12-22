import { describe, expect, it } from "vitest";
import { maximum, minimum, type Tensor, tensor } from "../../src/ndarray";

// Regression tests for results that the SIMD kernels of 1.7.0 got wrong. Expected values come
// from exact arithmetic or from the float64 Math functions, not from the TypeScript fallback.

const numbers = (t: Tensor): number[] => Array.from(t.data as Float32Array);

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
});
