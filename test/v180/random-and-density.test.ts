import { describe, expect, it } from "vitest";
import { expNonPositive } from "../../src/core/utils/exp";
import { rand, randn, setSeed } from "../../src/random";
import { __SeededRandom } from "../../src/random/random";
import { bootstrap, gaussian_kde } from "../../src/stats";

describe("seeded normal samples", () => {
  it("match 1.7.0 and leave the generator in the same state", () => {
    setSeed(7);
    const values = randn([5000], { dtype: "float64" }).data as Float64Array;
    expect(values[0]).toBe(0.09901163428732583);
    expect(values[4999]).toBe(0.5285001384923521);
    expect(values.reduce((a, b) => a + b, 0)).toBe(53.541736588289204);
    expect(rand([1], { dtype: "float64" }).data[0]).toBe(0.6373343283776194);
  });

  it("are the same in bulk and one by one, tails included", () => {
    const bulk = new __SeededRandom(99n);
    const single = new __SeededRandom(99n);
    const out = new Float64Array(200_000);
    bulk.fillNormal(out, out.length);
    let largest = 0;
    let different = 0;
    for (const value of out) {
      if (!Object.is(value, single.nextNormal())) different++;
      largest = Math.max(largest, Math.abs(value));
    }
    expect(different).toBe(0);
    // Beyond 3.4426 a sample comes from the tail.
    expect(largest).toBeGreaterThan(3.4426);
    expect(bulk.nextUint32()).toBe(single.nextUint32());
  });
});

describe("bootstrap", () => {
  const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;

  it("gives the interval of 1.7.0 for a seed", () => {
    const result = bootstrap([2, 4, 4, 5, 7, 9], mean, { seed: 42, nResamples: 50 });
    expect(result.estimate).toBe(5.166666666666667);
    expect(result.ci).toEqual([3.8708333333333336, 6.887499999999999]);
  });

  it("gives the statistic a fresh array that it may change", () => {
    const data = [5, 1, 4, 2, 3];
    const seen = new Set<number[]>();
    bootstrap(
      data,
      (xs) => {
        seen.add(xs);
        xs.sort((a, b) => a - b);
        return xs[2] as number;
      },
      { seed: 1, nResamples: 20 }
    );
    expect(data).toEqual([5, 1, 4, 2, 3]);
    expect(seen.size).toBe(21);
  });
});

describe("expNonPositive", () => {
  it("is within 2 ULP of the exact value over the whole range", () => {
    let worst = 0;
    for (let i = 0; i <= 200_000; i++) {
      const x = -708 * (i / 200_000) ** 2;
      const exact = Math.exp(x);
      worst = Math.max(worst, Math.abs(expNonPositive(x) - exact) / exact);
    }
    expect(worst).toBeLessThan(2 * Number.EPSILON);
  });

  it("handles the ends of the range", () => {
    expect(expNonPositive(0)).toBe(1);
    expect(expNonPositive(-0)).toBe(1);
    expect(expNonPositive(-1e-300)).toBe(1);
    expect(expNonPositive(-745)).toBe(5e-324);
    expect(expNonPositive(-745.1332191019411)).toBe(5e-324);
    expect(expNonPositive(-746)).toBe(0);
    expect(expNonPositive(Number.NEGATIVE_INFINITY)).toBe(0);
    expect(expNonPositive(Number.NaN)).toBeNaN();
  });
});

describe("gaussian_kde", () => {
  it("agrees with a direct sum, far from the data and for NaN too", () => {
    const data = Array.from({ length: 200 }, (_, i) => Math.sin(i) * 3);
    const kde = gaussian_kde(data, { bwMethod: 0.4 });
    const density = kde.evaluate([-2.5, 0, 1.7, 4.5, 60, Number.NaN]);
    [-2.5, 0, 1.7, 4.5].forEach((x, i) => {
      let sum = 0;
      for (const d of data) sum += Math.exp(-0.5 * ((x - d) / 0.4) ** 2);
      const expected = sum / (200 * 0.4 * Math.sqrt(2 * Math.PI));
      expect(Math.abs((density[i] as number) - expected) / expected).toBeLessThan(1e-13);
    });
    expect(density[4]).toBe(0);
    expect(density[5]).toBeNaN();
  });
});
