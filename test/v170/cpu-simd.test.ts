import { describe, expect, it } from "vitest";
import {
  isCpuSimdAvailable,
  simdArangeF32,
  simdBinaryF32,
  simdBinaryF64,
  simdCholeskyF64,
  simdClassifyF32,
  simdClipF32,
  simdCompareF32,
  simdGemmF32NN,
  simdGemmF32NT,
  simdGemmF32TN,
  simdGemmF64NN,
  simdGemmF64NT,
  simdGemmF64TN,
  simdLuFactorF64,
  simdLuFactorSolveF64,
  simdLuSolveF64,
  simdMaxF32,
  simdMinF32,
  simdSinCosF32,
  simdSumF32,
  simdSumSqCenteredF32,
  simdSumSqF64,
  simdUnaryF32,
  simdUnaryF64,
} from "../../src/core/backend/cpu_simd";
import { sum, tensor } from "../../src/ndarray";

function seededArray(n: number, seed = 42, scale = 2): number[] {
  let s = seed >>> 0;
  const out: number[] = new Array(n);
  for (let i = 0; i < n; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    out[i] = ((s / 0xffffffff) * 2 - 1) * scale;
  }
  return out;
}

describe("CPU WASM SIMD accelerator kernels", () => {
  it("loads and initializes synchronously in Node", () => {
    expect(isCpuSimdAvailable()).toBe(true);
  });

  it("matches reference GEMM NN, NT, and TN in float32 across odd and aligned sizes", () => {
    const cases: [number, number, number][] = [
      [1, 1, 1],
      [3, 5, 7],
      [7, 13, 11],
      [16, 20, 24],
      [19, 17, 23],
    ];
    for (const [m, k, n] of cases) {
      const a = Float32Array.from(seededArray(m * k, m * 31 + k));
      const b = Float32Array.from(seededArray(k * n, k * 17 + n));
      const outNN = new Float32Array(m * n);
      expect(simdGemmF32NN(a, 0, b, 0, outNN, 0, m, k, n)).toBe(true);
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
          let s = 0;
          for (let p = 0; p < k; p++) s += (a[i * k + p] as number) * (b[p * n + j] as number);
          expect(outNN[i * n + j]).toBeCloseTo(s, 4);
        }
      }

      const bNT = Float32Array.from(seededArray(n * k, n * 19 + k));
      const outNT = new Float32Array(m * n);
      expect(simdGemmF32NT(a, 0, bNT, 0, outNT, 0, m, k, n)).toBe(true);
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
          let s = 0;
          for (let p = 0; p < k; p++) s += (a[i * k + p] as number) * (bNT[j * k + p] as number);
          expect(outNT[i * n + j]).toBeCloseTo(s, 4);
        }
      }

      const aTN = Float32Array.from(seededArray(k * m, k * 23 + m));
      const outTN = new Float32Array(m * n);
      expect(simdGemmF32TN(aTN, 0, b, 0, outTN, 0, m, k, n)).toBe(true);
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
          let s = 0;
          for (let p = 0; p < k; p++) s += (aTN[p * m + i] as number) * (b[p * n + j] as number);
          expect(outTN[i * n + j]).toBeCloseTo(s, 4);
        }
      }
    }
  });

  it("matches reference GEMM NN, NT, and TN in float64 across odd and aligned sizes", () => {
    const cases: [number, number, number][] = [
      [1, 1, 1],
      [3, 5, 7],
      [9, 11, 13],
      [16, 16, 16],
    ];
    for (const [m, k, n] of cases) {
      const a = Float64Array.from(seededArray(m * k, m * 7 + k));
      const b = Float64Array.from(seededArray(k * n, k * 13 + n));
      const outNN = new Float64Array(m * n);
      expect(simdGemmF64NN(a, 0, b, 0, outNN, 0, m, k, n)).toBe(true);
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
          let s = 0;
          for (let p = 0; p < k; p++) s += (a[i * k + p] as number) * (b[p * n + j] as number);
          expect(outNN[i * n + j]).toBeCloseTo(s, 11);
        }
      }

      const bNT = Float64Array.from(seededArray(n * k, n * 11 + k));
      const outNT = new Float64Array(m * n);
      expect(simdGemmF64NT(a, 0, bNT, 0, outNT, 0, m, k, n)).toBe(true);
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
          let s = 0;
          for (let p = 0; p < k; p++) s += (a[i * k + p] as number) * (bNT[j * k + p] as number);
          expect(outNT[i * n + j]).toBeCloseTo(s, 11);
        }
      }

      const aTN = Float64Array.from(seededArray(k * m, k * 29 + m));
      const outTN = new Float64Array(m * n);
      expect(simdGemmF64TN(aTN, 0, b, 0, outTN, 0, m, k, n)).toBe(true);
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < n; j++) {
          let s = 0;
          for (let p = 0; p < k; p++) s += (aTN[p * m + i] as number) * (b[p * n + j] as number);
          expect(outTN[i * n + j]).toBeCloseTo(s, 11);
        }
      }
    }
  });

  it("factors and solves linear systems via LU and Cholesky", () => {
    const n = 15;
    const raw = seededArray(n * n, 99, 1);
    const a = new Float64Array(n * n);
    // Build SPD matrix A = R^T R + 5I
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        let s = i === j ? 5 : 0;
        for (let k = 0; k < n; k++) s += (raw[k * n + i] as number) * (raw[k * n + j] as number);
        a[i * n + j] = s;
      }
    }
    const b = Float64Array.from(seededArray(n * 3, 123));
    const lu = a.slice();
    const piv = new Int32Array(n);
    const sign = simdLuFactorF64(lu, piv, n);
    expect(sign === 1 || sign === -1).toBe(true);

    const x = new Float64Array(n * 3);
    expect(simdLuSolveF64(lu, piv, b, x, n, 3)).toBe(true);
    const xCombined = new Float64Array(n * 3);
    expect(simdLuFactorSolveF64(a, b, xCombined, n, 3)).toBe(sign);

    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) {
        let ax = 0;
        for (let j = 0; j < n; j++) ax += (a[i * n + j] as number) * (x[j * 3 + c] as number);
        expect(ax).toBeCloseTo(b[i * 3 + c] as number, 10);
        expect(xCombined[i * 3 + c]).toBeCloseTo(x[i * 3 + c] as number, 12);
      }
    }

    const L = new Float64Array(n * n);
    expect(simdCholeskyF64(a, L, n)).toBe(-1);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        let s = 0;
        for (let k = 0; k < n; k++) s += (L[i * n + k] as number) * (L[j * n + k] as number);
        expect(s).toBeCloseTo(a[i * n + j] as number, 10);
      }
    }
  });

  it("matches IEEE-754 semantics for elementwise binary, unary, transcendentals, classify, and reductions", () => {
    const a32 = Float32Array.from([
      -100,
      -10,
      -2.5,
      -1.5,
      -0.5,
      -0.4,
      -0,
      0,
      0.2,
      0.5,
      1.5,
      2.5,
      3.7,
      10,
      88,
      100,
      Number.NaN,
      Number.POSITIVE_INFINITY,
      Number.NEGATIVE_INFINITY,
      1e-40,
    ]);
    const b32 = Float32Array.from(seededArray(a32.length, 7));
    const out32 = new Float32Array(a32.length);

    expect(simdBinaryF32("add", a32, b32, out32)).toBe(true);
    for (let i = 0; i < a32.length; i++) {
      const ref = Math.fround((a32[i] as number) + (b32[i] as number));
      if (Number.isNaN(ref)) expect(Number.isNaN(out32[i])).toBe(true);
      else expect(out32[i]).toBe(ref);
    }

    // Banker's rounding preserves -0 and halves to even
    expect(simdUnaryF32("round", a32, out32)).toBe(true);
    expect(out32[2]).toBe(-2); // -2.5 -> -2
    expect(out32[3]).toBe(-2); // -1.5 -> -2
    expect(Object.is(out32[4], -0)).toBe(true); // -0.5 -> -0
    expect(Object.is(out32[5], -0)).toBe(true); // -0.4 -> -0
    expect(Object.is(out32[9], 0)).toBe(true); // 0.5 -> +0
    expect(out32[10]).toBe(2); // 1.5 -> 2
    expect(out32[11]).toBe(2); // 2.5 -> 2

    // exp / sigmoid / tanh / log accuracy and special values
    expect(simdUnaryF32("exp", a32, out32)).toBe(true);
    for (let i = 0; i < a32.length; i++) {
      const ref = Math.fround(Math.exp(a32[i] as number));
      if (Number.isNaN(ref)) expect(Number.isNaN(out32[i])).toBe(true);
      else if (!Number.isFinite(ref) || ref === 0) expect(out32[i]).toBe(ref);
      else
        expect(Math.abs((out32[i] as number) - ref) / Math.max(Math.abs(ref), 1e-30)).toBeLessThan(
          1e-5
        );
    }

    expect(simdUnaryF32("sigmoid", a32, out32)).toBe(true);
    for (let i = 0; i < a32.length; i++) {
      const x = a32[i] as number;
      const ref = Math.fround(1 / (1 + Math.exp(-x)));
      if (Number.isNaN(ref)) expect(Number.isNaN(out32[i])).toBe(true);
      else expect(out32[i]).toBeCloseTo(ref, 5);
    }

    expect(simdUnaryF32("tanh", a32, out32)).toBe(true);
    for (let i = 0; i < a32.length; i++) {
      const ref = Math.fround(Math.tanh(a32[i] as number));
      if (Number.isNaN(ref)) expect(Number.isNaN(out32[i])).toBe(true);
      else expect(out32[i]).toBeCloseTo(ref, 5);
    }

    expect(simdUnaryF32("log", a32, out32)).toBe(true);
    for (let i = 0; i < a32.length; i++) {
      const ref = Math.fround(Math.log(a32[i] as number));
      if (Number.isNaN(ref)) expect(Number.isNaN(out32[i])).toBe(true);
      else if (!Number.isFinite(ref)) expect(out32[i]).toBe(ref);
      else
        expect(Math.abs((out32[i] as number) - ref) / Math.max(Math.abs(ref), 1)).toBeLessThan(
          1e-5
        );
    }

    // sin / cos on bounded range
    const trigIn = Float32Array.from(seededArray(37, 5, 100));
    const trigOut = new Float32Array(37);
    expect(simdSinCosF32(trigIn, trigOut, false)).toBe(true);
    for (let i = 0; i < trigIn.length; i++) {
      expect(trigOut[i]).toBeCloseTo(Math.sin(trigIn[i] as number), 5);
    }
    expect(simdSinCosF32(trigIn, trigOut, true)).toBe(true);
    for (let i = 0; i < trigIn.length; i++) {
      expect(trigOut[i]).toBeCloseTo(Math.cos(trigIn[i] as number), 5);
    }
    // Rejects out-of-range / NaN cleanly
    expect(simdSinCosF32(a32, out32, false)).toBe(false);

    // clip
    expect(simdClipF32(a32, out32, -1, 2)).toBe(true);
    expect(out32[0]).toBe(-1);
    expect(out32[15]).toBe(2);
    expect(Number.isNaN(out32[16])).toBe(true);

    // classify
    const cls = new Uint8Array(a32.length);
    expect(simdClassifyF32(a32, cls, 0)).toBe(true);
    for (let i = 0; i < a32.length; i++) expect(cls[i]).toBe(Number.isNaN(a32[i]) ? 1 : 0);
    expect(simdClassifyF32(a32, cls, 1)).toBe(true);
    for (let i = 0; i < a32.length; i++)
      expect(cls[i]).toBe(!Number.isFinite(a32[i]) && !Number.isNaN(a32[i]) ? 1 : 0);
    expect(simdClassifyF32(a32, cls, 2)).toBe(true);
    for (let i = 0; i < a32.length; i++) expect(cls[i]).toBe(Number.isFinite(a32[i]) ? 1 : 0);

    // f64 binary + unary + reductions
    const a64 = Float64Array.from(seededArray(35, 11, 5));
    const b64 = Float64Array.from(seededArray(35, 19, 5));
    const out64 = new Float64Array(35);
    expect(simdBinaryF64("mul", a64, b64, out64)).toBe(true);
    for (let i = 0; i < a64.length; i++)
      expect(out64[i]).toBe((a64[i] as number) * (b64[i] as number));
    expect(
      simdUnaryF64("round", Float64Array.from([-2.5, -1.5, 0.5, 2.5]), out64.subarray(0, 4))
    ).toBe(true);
    expect(Array.from(out64.subarray(0, 4))).toEqual([-2, -2, 0, 2]);

    const f32Arr = Float32Array.from(seededArray(77, 13, 10));
    let refSum = 0;
    let refMax = Number.NEGATIVE_INFINITY;
    let refMin = Number.POSITIVE_INFINITY;
    for (const v of f32Arr) {
      refSum += v;
      if (v > refMax) refMax = v;
      if (v < refMin) refMin = v;
    }
    expect(simdSumF32(f32Arr)).toBeCloseTo(refSum, 9);
    expect(simdMaxF32(f32Arr)).toBe(refMax);
    expect(simdMinF32(f32Arr)).toBe(refMin);
    const mean = refSum / f32Arr.length;
    let refVar = 0;
    for (const v of f32Arr) refVar += (v - mean) ** 2;
    expect(simdSumSqCenteredF32(f32Arr, mean)).toBeCloseTo(refVar, 9);

    let refSum64 = 0;
    let refSq64 = 0;
    for (const v of a64) {
      refSum64 += v;
      refSq64 += v * v;
    }
    expect(sum(tensor(a64)).item()).toBeCloseTo(refSum64, 11);
    expect(simdSumSqF64(a64)).toBeCloseTo(refSq64, 11);
  });

  it("matches IEEE-754 semantics for expm1, log1p, log2, log10, sinh, cosh, arange, and cmp_f32", () => {
    const vals = Float32Array.from([
      -10,
      -0.5,
      -1e-4,
      0,
      1e-4,
      0.03,
      0.5,
      2.5,
      10,
      Number.NaN,
      Number.POSITIVE_INFINITY,
      Number.NEGATIVE_INFINITY,
    ]);
    const out = new Float32Array(vals.length);

    expect(simdUnaryF32("expm1", vals, out)).toBe(true);
    for (let i = 0; i < vals.length; i++) {
      const ref = Math.expm1(vals[i] as number);
      if (Number.isNaN(ref)) expect(Number.isNaN(out[i])).toBe(true);
      else if (!Number.isFinite(ref)) expect(out[i]).toBe(ref);
      else
        expect(Math.abs((out[i] as number) - ref)).toBeLessThanOrEqual(1e-5 * Math.abs(ref) + 1e-6);
    }

    const log1pVals = Float32Array.from([
      -2,
      -1,
      -0.5,
      -1e-4,
      0,
      1e-4,
      0.03,
      1,
      10,
      Number.NaN,
      Number.POSITIVE_INFINITY,
    ]);
    const log1pOut = new Float32Array(log1pVals.length);
    expect(simdUnaryF32("log1p", log1pVals, log1pOut)).toBe(true);
    for (let i = 0; i < log1pVals.length; i++) {
      const ref = Math.log1p(log1pVals[i] as number);
      if (Number.isNaN(ref)) expect(Number.isNaN(log1pOut[i])).toBe(true);
      else if (!Number.isFinite(ref)) expect(log1pOut[i]).toBe(ref);
      else
        expect(Math.abs((log1pOut[i] as number) - ref)).toBeLessThanOrEqual(
          1e-5 * Math.abs(ref) + 1e-6
        );
    }

    const pos = Float32Array.from([
      0.125,
      0.5,
      1,
      2,
      10,
      100,
      0,
      -1,
      Number.NaN,
      Number.POSITIVE_INFINITY,
    ]);
    const posOut = new Float32Array(pos.length);
    expect(simdUnaryF32("log2", pos, posOut)).toBe(true);
    for (let i = 0; i < pos.length; i++) {
      const ref = Math.log2(pos[i] as number);
      if (Number.isNaN(ref)) expect(Number.isNaN(posOut[i])).toBe(true);
      else if (!Number.isFinite(ref)) expect(posOut[i]).toBe(ref);
      else expect(posOut[i]).toBeCloseTo(ref, 5);
    }
    expect(simdUnaryF32("log10", pos, posOut)).toBe(true);
    for (let i = 0; i < pos.length; i++) {
      const ref = Math.log10(pos[i] as number);
      if (Number.isNaN(ref)) expect(Number.isNaN(posOut[i])).toBe(true);
      else if (!Number.isFinite(ref)) expect(posOut[i]).toBe(ref);
      else expect(posOut[i]).toBeCloseTo(ref, 5);
    }

    for (const [op, fn] of [
      ["sinh", Math.sinh],
      ["cosh", Math.cosh],
    ] as const) {
      expect(simdUnaryF32(op, vals, out)).toBe(true);
      for (let i = 0; i < vals.length; i++) {
        const ref = fn(vals[i] as number);
        if (Number.isNaN(ref)) expect(Number.isNaN(out[i])).toBe(true);
        else if (!Number.isFinite(ref)) expect(out[i]).toBe(ref);
        else
          expect(Math.abs((out[i] as number) - ref)).toBeLessThanOrEqual(
            1e-5 * Math.abs(ref) + 1e-6
          );
      }
    }

    const ar = new Float32Array(37);
    expect(simdArangeF32(ar, -2.5, 0.25)).toBe(true);
    for (let i = 0; i < ar.length; i++) expect(ar[i]).toBe(Math.fround(-2.5 + i * 0.25));

    const ca = Float32Array.from([1, 2, 3, Number.NaN, -0, 5, 7]);
    const cb = Float32Array.from([1, 3, 2, 1, 0, Number.NaN, 7]);
    const cout = new Uint8Array(ca.length);
    for (const op of ["eq", "neq", "gt", "ge", "lt", "le"] as const) {
      expect(simdCompareF32(op, ca, cb, cout)).toBe(true);
      for (let i = 0; i < ca.length; i++) {
        const x = ca[i] as number;
        const y = cb[i] as number;
        const expected =
          op === "eq"
            ? x === y
            : op === "neq"
              ? x !== y
              : op === "gt"
                ? x > y
                : op === "ge"
                  ? x >= y
                  : op === "lt"
                    ? x < y
                    : x <= y;
        expect(cout[i]).toBe(expected ? 1 : 0);
      }
    }
  });
});
