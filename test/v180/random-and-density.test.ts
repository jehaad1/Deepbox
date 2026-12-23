import { describe, expect, it } from "vitest";
import { expNonPositive } from "../../src/core/utils/exp";
import { svd } from "../../src/linalg";
import { tensor } from "../../src/ndarray";
import { beta, chi2, gamma, rand, randn, setSeed } from "../../src/random";
import { __gammaLarge, __randomBelow, __SeededRandom } from "../../src/random/random";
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

describe("gamma, chi2 and beta samples", () => {
  const next = () => rand([1], { dtype: "float64" }).data[0];

  it("are the same in bulk and one by one", () => {
    for (const shape of [1, 1.5, 7, 400]) {
      setSeed(5);
      const bulk = [...(gamma(shape, 3, [3000], { dtype: "float64" }).data as Float64Array)];
      const after = next();
      setSeed(5);
      expect(bulk).toEqual(Array.from({ length: 3000 }, () => __gammaLarge(shape) * 3));
      expect(next()).toBe(after);
      setSeed(5);
      const squares = [...(chi2(2 * shape, [3000], { dtype: "float64" }).data as Float64Array)];
      setSeed(5);
      expect(squares).toEqual(Array.from({ length: 3000 }, () => __gammaLarge(shape) * 2));
    }
  });

  it("give beta samples from alternating shapes, across blocks", () => {
    setSeed(6);
    const values = [...(beta(2, 5, [2500], { dtype: "float64" }).data as Float64Array)];
    const after = next();
    setSeed(6);
    const expected = Array.from({ length: 2500 }, () => {
      const x = __gammaLarge(2);
      return x / (x + __gammaLarge(5));
    });
    expect(values).toEqual(expected);
    expect(next()).toBe(after);
  });

  it("give beta samples for shapes whose sum overflows", () => {
    // 1.7.0 threw here.
    const values = beta(1.7e308, 1.7e308, [4], { dtype: "float64" }).data as Float64Array;
    for (const value of values) expect(value).toBeCloseTo(0.5, 10);
  });
});

describe("__randomBelow", () => {
  it("reduces a word exactly like integer arithmetic", () => {
    let state = 1;
    const word = () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return state;
    };
    let different = 0;
    for (let i = 0; i < 50_000; i++) {
      const bound = i % 3 === 0 ? 1 + (i % 50) : 2_097_152 - (i % 5000);
      let w = word();
      const first = w;
      let used = 0;
      const threshold = 2n ** 32n % BigInt(bound);
      while ((BigInt(w) * BigInt(bound)) % 2n ** 32n < threshold) w = word();
      const expected = Number((BigInt(w) * BigInt(bound)) >> 32n);
      const end = state;
      state = first;
      const got = __randomBelow(() => (used++ === 0 ? first : word()) / 2 ** 32, bound);
      if (got !== expected || state !== end) different++;
    }
    expect(different).toBe(0);
  });
});

describe("svd", () => {
  it("rebuilds tall, wide, square and rank-deficient matrices", () => {
    for (const [m, n] of [
      [9, 4],
      [4, 9],
      [12, 12],
      [1, 5],
      [5, 1],
    ] as const) {
      for (const deficient of [false, true]) {
        const a = Array.from({ length: m }, (_, i) =>
          Array.from({ length: n }, (_, j) => (deficient ? (i + 1) * (j + 1) : Math.sin(i * n + j)))
        );
        const [u, s, vt] = svd(tensor(a, { dtype: "float64" }), false);
        const k = Math.min(m, n);
        for (let i = 0; i < m; i++) {
          for (let j = 0; j < n; j++) {
            let sum = 0;
            for (let r = 0; r < k; r++) {
              sum += Number(u.at(i, r)) * Number(s.at(r)) * Number(vt.at(r, j));
            }
            expect(Math.abs(sum - (a[i]?.[j] as number))).toBeLessThan(1e-12 * (1 + m * n));
          }
        }
      }
    }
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
