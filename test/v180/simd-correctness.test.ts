import { describe, expect, it } from "vitest";
import {
  simdBinaryF32,
  simdGemmF32NN,
  simdGemmF32NT,
  simdGemmF32TN,
  simdGemmF64NT,
  simdLuFactorF64,
  simdMaxF32,
  simdSumF64,
  simdUnaryF32,
} from "../../src/core/backend/cpu_simd";
import { DataValidationError } from "../../src/core/errors";
import { inv, solve } from "../../src/linalg";
import { pairwiseEuclidean } from "../../src/metrics";
import {
  cos,
  dot,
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
  transpose,
} from "../../src/ndarray";
import { Linear } from "../../src/nn";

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

  it("float32 products do not overflow while the float64 accumulation is finite", () => {
    const signs = Array.from({ length: 32 }, () =>
      Array.from({ length: 32 }, (_, j) => (j % 4 < 2 ? 1e20 : -1e20))
    );
    const a = tensor(signs, { dtype: "float32" });
    const b = tensor(
      signs.map((row) => row.map(() => 3e18)),
      { dtype: "float32" }
    );
    const aT = tensor(
      signs.map((_, i) => signs.map((row) => row[i] as number)),
      { dtype: "float32" }
    );
    for (const product of [dot(a, b), dot(a, transpose(b)), dot(transpose(aT), b)]) {
      expect(numbers(product).every((v) => v === 0)).toBe(true);
    }
    const layer = new Linear(32, 32, { bias: false });
    for (const weight of layer.parameters()) {
      (weight.tensor.data as Float32Array).set(b.data as Float32Array);
    }
    expect(numbers(layer.forward(a) as Tensor).every((v) => v === 0)).toBe(true);
  });

  it("float64 products by a transposed matrix do not overflow in lane order", () => {
    // Sequentially each row cancels pair by pair. Summed lane by lane it is Infinity - Infinity.
    const a = tensor(
      Array.from({ length: 32 }, () =>
        Array.from({ length: 32 }, (_, j) => (j % 2 === 0 ? 1e308 : -1e308))
      ),
      { dtype: "float64" }
    );
    const ones = tensor(
      Array.from({ length: 32 }, () => new Array<number>(32).fill(1)),
      { dtype: "float64" }
    );
    expect(numbers(dot(a, transpose(ones))).every((v) => v === 0)).toBe(true);
  });

  describe("routing of products that are not finite", () => {
    const m = 3;
    const k = 8;
    // The width moves the affected column through the blocks and the tail of the finiteness check.
    const widths = [1, 2, 3, 5, 16, 17, 33];
    // Added in order this column cancels, but float32 sums, or float64 sums per lane, overflow.
    const column32 = [3e38, 3e38, -3e38, -3e38, 1, 1, 1, 1];
    const column64 = [1e308, -1e308, 1e308, -1e308, 1, 1, 1, 1];

    /** A is all ones, B is all ones except column `col`. Both can be changed before the product. */
    const cases = (["NN", "NT", "TN", "NT64"] as const).map((kind) => ({
      kind,
      run(
        width: number,
        col: number,
        change: (a: Float32Array | Float64Array, b: Float32Array | Float64Array) => void
      ) {
        const wide = kind === "NT64";
        const make = (length: number) => new (wide ? Float64Array : Float32Array)(length).fill(1);
        const a = make(m * k);
        const b = make(k * width);
        (wide ? column64 : column32).forEach((v, p) => {
          b[kind === "NN" || kind === "TN" ? p * width + col : col * k + p] = v;
        });
        change(a, b);
        const out = make(m * width);
        let used: boolean;
        if (a instanceof Float64Array || b instanceof Float64Array || out instanceof Float64Array) {
          used = simdGemmF64NT(
            a as Float64Array,
            0,
            b as Float64Array,
            0,
            out as Float64Array,
            0,
            m,
            k,
            width
          );
        } else {
          const gemm = { NN: simdGemmF32NN, NT: simdGemmF32NT, TN: simdGemmF32TN, NT64: null }[
            kind
          ];
          if (gemm === null) throw new Error("NT64 uses float64 arrays");
          used = gemm(a, 0, b, 0, out, 0, m, k, width);
        }
        return { used, out };
      },
    }));

    for (const { kind, run } of cases) {
      it(`${kind}: finite inputs that overflow take the TypeScript path`, () => {
        for (const width of widths) {
          for (let col = 0; col < width; col++) {
            const { used, out } = run(width, col, () => undefined);
            expect(used).toBe(false);
            expect(out.every((v) => v === 1)).toBe(true);
          }
        }
      });

      it(`${kind}: a NaN or infinite input keeps the SIMD result`, () => {
        for (const special of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
          for (const width of widths) {
            for (let i = 0; i < m * k; i++) {
              const { used, out } = run(width, width - 1, (a) => {
                a[i] = special;
              });
              expect(used).toBe(true);
              expect(out.some((v) => !Number.isFinite(v))).toBe(true);
            }
            for (let i = 0; i < k * width; i++) {
              const { used, out } = run(width, width - 1, (_, b) => {
                b[i] = special;
              });
              expect(used).toBe(true);
              expect(out.some((v) => !Number.isFinite(v))).toBe(true);
            }
          }
        }
      });

      it(`${kind}: large finite results keep the SIMD path`, () => {
        // Every value is finite, but their float64 sum is not.
        const large = kind === "NT64" ? 1e308 : 1e37;
        const { used, out } = run(33, 0, (a, b) => {
          a.fill(0);
          for (let i = 0; i < a.length; i++) a[i] = i % k === 0 || kind === "TN" ? 1 : 0;
          b.fill(kind === "TN" ? large / k : large);
        });
        expect(used).toBe(true);
        expect(out.every((v) => Math.abs(v / large - 1) < 1e-6)).toBe(true);
      });
    }
  });

  it("inv and solve report overflow during the factorization", () => {
    const size = 17;
    // Elimination doubles the last column at every step, past the float64 range.
    const a = tensor(
      Array.from({ length: size }, (_, i) =>
        Array.from({ length: size }, (_, j) =>
          j === size - 1 ? 1.5e308 : i === j ? 1 : i > j ? -1 : 0
        )
      ),
      { dtype: "float64" }
    );
    const b = tensor(new Array<number>(size).fill(1), { dtype: "float64" });
    const overflow = "overflowed during LU factorization";
    expect(() => inv(a)).toThrow(DataValidationError);
    expect(() => inv(a)).toThrow(overflow);
    expect(() => solve(a, b)).toThrow(overflow);
    expect(() => solve(a, b.reshape([size, 1]))).toThrow(overflow);
  });

  it("pairwiseEuclidean keeps its accuracy for rows far from the origin", () => {
    const offset = 2 ** 30;
    const near = Array.from({ length: 40 }, (_, i) =>
      Array.from({ length: 9 }, (_, j) => ((i * 7 + j * 5) % 11) / 8)
    );
    const shifted = tensor(
      near.map((row) => row.map((v) => v + offset)),
      { dtype: "float64" }
    );
    const d = pairwiseEuclidean(shifted).toArray() as number[][];
    // The shift is exact in float64, so the distances are those of the unshifted rows.
    near.forEach((row, i) => {
      near.forEach((other, j) => {
        const want = Math.sqrt(row.reduce((s, v, k) => s + (v - (other[k] as number)) ** 2, 0));
        expect(d[i]?.[j]).toBeCloseTo(want, 12);
      });
    });
    const same = pairwiseEuclidean(shifted, shifted).toArray() as number[][];
    for (let i = 0; i < 40; i++) expect(same[i]?.[i]).toBe(0);
  });

  it("pairwiseEuclidean is accurate for every block size, spread or close rows", () => {
    const rows = (count: number, d: number, seed: number, offset: number): number[][] =>
      Array.from({ length: count }, (_, i) =>
        Array.from({ length: d }, (_, j) => offset + (((i + seed) * 37 + j * 11) % 101) / 64 - 0.75)
      );
    const check = (x: number[][], y?: number[][]): void => {
      const tx = tensor(x, { dtype: "float64" });
      const got =
        y === undefined
          ? pairwiseEuclidean(tx)
          : pairwiseEuclidean(tx, tensor(y, { dtype: "float64" }));
      const values = got.toArray() as number[][];
      const others = y ?? x;
      expect(got.shape).toEqual([x.length, others.length]);
      x.forEach((row, i) => {
        others.forEach((other, j) => {
          const want = Math.hypot(...row.map((v, k) => v - (other[k] as number)));
          const v = values[i]?.[j] as number;
          expect(Math.abs(v - want)).toBeLessThanOrEqual(want * 1e-11);
          if (y === undefined) expect(v).toBe(values[j]?.[i]);
        });
      });
    };
    // 40 or more features with two inputs use the matrix product, everything else the differences.
    for (const [n, m, d] of [
      [1, 1, 2049],
      [1, 7, 300],
      [2, 3, 401],
      [3, 5, 257],
      [5, 9, 64],
      [9, 6, 41],
      [30, 31, 39],
      [33, 34, 3],
      [50, 47, 1],
    ] as const) {
      // Offset 2^20 leaves the matrix product no correct digits, so every pair is close.
      for (const offset of [0, 2 ** 20]) {
        check(rows(n, d, 0, offset), rows(m, d, 5, offset));
        check(rows(Math.max(n, m), d, 0, offset));
      }
    }
    // A few close pairs among spread rows, equal rows and a row of zeros.
    const x = rows(20, 48, 0, 0).map((row, i) => row.map((v) => v * (i + 1)));
    const y = x.map((row, i) => row.map((v) => (i % 5 === 0 ? v * (1 + 2 ** -30) : v + i + 1)));
    check(x, y);
    check(
      x,
      x.map((row) => [...row])
    );
    check([...x, new Array<number>(48).fill(0)], y);
  });

  it("pairwiseEuclidean scales values whose squares overflow or underflow", () => {
    for (const scale of [1e200, 1e-200, 1e-160]) {
      for (const d of [6, 48]) {
        const x = Array.from({ length: 24 }, (_, i) =>
          Array.from({ length: d }, (_, j) => (((i * 7 + j * 5) % 11) - 5) * scale)
        );
        // With small values, also rows of ordinary size next to the small ones.
        if (scale < 1) x[3] = x[4] = new Array<number>(d).fill(1);
        const tx = tensor(x, { dtype: "float64" });
        const ty = tensor(x, { dtype: "float64" });
        for (const got of [pairwiseEuclidean(tx), pairwiseEuclidean(tx, ty)]) {
          const values = got.toArray() as number[][];
          x.forEach((row, i) => {
            x.forEach((other, j) => {
              const want =
                Math.hypot(...row.map((v, k) => v / scale - (other[k] as number) / scale)) * scale;
              expect(Math.abs((values[i]?.[j] as number) - want)).toBeLessThanOrEqual(want * 1e-12);
            });
          });
        }
      }
    }
  });

  it("reports unavailable for buffers of 2 GiB and more", () => {
    // Only the length is read before the cap check, so no such buffer is allocated.
    const huge = (length: number) => ({ length }) as unknown as Float32Array;
    for (const length of [2 ** 28 + 1, 2 ** 29, 2 ** 30, 2 ** 31, 2 ** 32]) {
      expect(simdMaxF32(huge(length))).toBeNull();
      expect(simdUnaryF32("abs", huge(length), huge(length))).toBe(false);
      expect(simdBinaryF32("add", huge(length), huge(length), huge(length))).toBe(false);
    }
    const none = new Float32Array(0);
    expect(simdGemmF32NN(none, 0, none, 0, none, 0, 2 ** 15, 2 ** 15, 1)).toBe(false);
    expect(simdLuFactorF64(new Float64Array(0), new Int32Array(0), 2 ** 15)).toBeNull();
  });
});
