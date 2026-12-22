import { describe, expect, it } from "vitest";
import { simdMaxF32, simdMinF32 } from "../../src/core/backend/cpu_simd";
import { max, min, slice, tensor } from "../../src/ndarray";

const values = (n: number) => Float32Array.from({ length: n }, (_, i) => ((i * 7919) % 1009) - 504);

describe("float32 max and min kernels", () => {
  it("finds the extreme at every position for every tail length", () => {
    for (let n = 1; n <= 67; n++) {
      for (let at = 0; at < n; at++) {
        const a = values(n);
        a[at] = 5000;
        expect(simdMaxF32(a)).toBe(5000);
        a[at] = -5000;
        expect(simdMinF32(a)).toBe(-5000);
      }
    }
  });

  it("propagates NaN from every lane and the tail", () => {
    for (let at = 0; at < 67; at++) {
      const a = values(67);
      a[at] = Number.NaN;
      expect(simdMaxF32(a)).toBeNaN();
      expect(simdMinF32(a)).toBeNaN();
    }
  });

  it("orders signed zeros and infinities", () => {
    const a = new Float32Array(40).fill(-0);
    a[21] = 0;
    expect(Object.is(simdMaxF32(a), 0)).toBe(true);
    expect(Object.is(simdMinF32(a), -0)).toBe(true);
    a[33] = -Infinity;
    a[5] = Infinity;
    expect(simdMaxF32(a)).toBe(Infinity);
    expect(simdMinF32(a)).toBe(-Infinity);
  });

  it("agrees with a scalar loop through the public API, including offset views", () => {
    const data = values(5003);
    const view = slice(tensor(data), { start: 3 });
    const tail = Array.from(data.subarray(3));
    expect(max(view).item()).toBe(tail.reduce((p, c) => Math.max(p, c)));
    expect(min(view).item()).toBe(tail.reduce((p, c) => Math.min(p, c)));
  });
});
