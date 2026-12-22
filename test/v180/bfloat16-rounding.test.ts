import { describe, expect, it } from "vitest";
import { roundToBFloat16, tensor } from "../../src/ndarray";

/** Reference: nearest multiple of the bfloat16 spacing at |x|, ties to even, in exact float64 steps. */
function reference(x: number): number {
  const abs = Math.abs(x);
  let e = Math.max(Math.floor(Math.log2(abs)), -126);
  if (e > -126 && 2 ** e > abs) e--;
  const ulp = 2 ** (e - 7);
  const q = abs / ulp;
  const lo = Math.floor(q);
  const n = q - lo > 0.5 || (q - lo === 0.5 && lo % 2 === 1) ? lo + 1 : lo;
  return Math.sign(x) * n * ulp;
}

describe("bfloat16 rounding from float64", () => {
  it("does not round twice around midpoints", () => {
    expect(roundToBFloat16(1 + 2 ** -8 + 2 ** -40)).toBe(1 + 2 ** -7);
    expect(roundToBFloat16(1 + 3 * 2 ** -8 - 2 ** -40)).toBe(1 + 2 ** -7);
    expect(roundToBFloat16(-(1 + 2 ** -8 + 2 ** -40))).toBe(-(1 + 2 ** -7));
    expect(tensor([1 + 2 ** -8 + 2 ** -40], { dtype: "bfloat16" }).toArray()).toEqual([
      1 + 2 ** -7,
    ]);
  });

  it("breaks exact ties to even", () => {
    expect(roundToBFloat16(1 + 2 ** -8)).toBe(1);
    expect(roundToBFloat16(1 + 3 * 2 ** -8)).toBe(1 + 2 ** -6);
  });

  it("matches an exact reference for normal, subnormal and near-midpoint values", () => {
    let state = 12345;
    const next = () => {
      state = (Math.imul(state, 1103515245) + 12345) >>> 0;
      return state / 2 ** 32;
    };
    for (let i = 0; i < 20_000; i++) {
      const base =
        (1 + Math.floor(next() * 128) / 128 + 2 ** -8) * 2 ** Math.floor(next() * 250 - 133);
      const nudge = [0, 2 ** -30, -(2 ** -30), 2 ** -50, -(2 ** -50), next() * 2 ** -8][
        i % 6
      ] as number;
      const x = base * (1 + nudge) * (i % 2 === 0 ? 1 : -1);
      expect(roundToBFloat16(x)).toBe(reference(x));
    }
  });

  it("keeps specials, overflow and signed zero", () => {
    expect(roundToBFloat16(Number.NaN)).toBeNaN();
    expect(roundToBFloat16(Infinity)).toBe(Infinity);
    expect(roundToBFloat16(3.4e38)).toBe(Infinity);
    expect(roundToBFloat16(-1e300)).toBe(-Infinity);
    expect(roundToBFloat16(3.3895e38)).toBe(255 * 2 ** 120);
    expect(roundToBFloat16(-0)).toBe(-0);
    expect(roundToBFloat16(1e-300)).toBe(0);
    expect(roundToBFloat16(-1e-300)).toBe(-0);
  });
});
