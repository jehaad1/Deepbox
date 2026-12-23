import { describe, expect, it } from "vitest";
import {
  simdGemm,
  simdGemmF64NT,
  withCpuSimdDisabled,
  withKernelRegisters,
} from "../../src/core/backend/cpu_simd";
import { dot, Tensor } from "../../src/ndarray";

// Matrix products are computed in blocks, with other code for the rows, columns and terms that
// remain. Every size around the block limits is compared with a plain loop, bit for bit where the
// documented order of the additions is ascending.

type FloatDType = "float32" | "float64";
type FloatArray = Float32Array | Float64Array;
type Layout = "rows" | "columns" | "gaps" | "steps" | "offset";

const LAYOUTS: readonly Layout[] = ["rows", "columns", "gaps", "steps", "offset"];
const SPECIALS = [0, -0, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, 1e30];

const make = (dtype: FloatDType, length: number): FloatArray =>
  dtype === "float32" ? new Float32Array(length) : new Float64Array(length);

/** Deterministic value of element (i, j), with special values mixed in when asked. */
function element(i: number, j: number, seed: number, specials: boolean): number {
  const n = i * 131 + j * 17 + seed;
  if (specials && n % 13 === 0) return SPECIALS[n % SPECIALS.length] ?? 0;
  return Math.sin(n) * 10;
}

/** A tensor of any matrix shape whose elements are stored in the given layout. */
function matrix(
  rows: number,
  cols: number,
  dtype: FloatDType,
  layout: Layout,
  seed: number,
  specials = false
): Tensor {
  const [strides, offset] = (
    {
      rows: [[cols, 1], 0],
      columns: [[1, rows], 0],
      gaps: [[cols + 3, 1], 2],
      steps: [[2 * cols, 2], 1],
      offset: [[cols, 1], 5],
    } satisfies Record<Layout, [[number, number], number]>
  )[layout];
  const [rowStride = 0, colStride = 0] = strides;
  const data = make(dtype, offset + (rows - 1) * rowStride + (cols - 1) * colStride + 1);
  // Elements outside the matrix must not be read into the result.
  data.fill(Number.NaN);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      data[offset + i * rowStride + j * colStride] = element(i, j, seed, specials);
    }
  }
  const shape = [rows, cols];
  return data instanceof Float32Array
    ? Tensor.fromTypedArray({ data, shape, strides, offset, dtype: "float32", device: "cpu" })
    : Tensor.fromTypedArray({ data, shape, strides, offset, dtype: "float64", device: "cpu" });
}

/** The product by its definition: float64 sums in ascending order, rounded once at the end. */
function reference(a: Tensor, b: Tensor, dtype: FloatDType): FloatArray {
  const [m = 0, k = 0] = a.shape;
  const n = b.shape[1] ?? 0;
  const out = make(dtype, m * n);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let sum = 0;
      for (let p = 0; p < k; p++) sum += Number(a.at(i, p)) * Number(b.at(p, j));
      out[i * n + j] = sum;
    }
  }
  return out;
}

function expectSameBits(actual: unknown, expected: FloatArray, label: string): void {
  const values = actual as FloatArray;
  expect(values.length, label).toBe(expected.length);
  for (let i = 0; i < expected.length; i++) {
    if (!Object.is(values[i], expected[i])) {
      throw new Error(`${label}, element ${i}: ${values[i]} instead of ${expected[i]}`);
    }
  }
}

describe("matrix product kernels", () => {
  const sizes: [number, number, number][] = [];
  for (const m of [1, 2, 3, 4, 5, 6, 7, 8, 11]) {
    for (const k of [1, 2, 3, 4, 5, 8, 9]) {
      for (const n of [1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 17]) sizes.push([m, k, n]);
    }
  }

  it("float64 products by an ordered B have the bits of an ascending sum", () => {
    for (const [m, k, n] of sizes) {
      for (const layout of ["rows", "columns"] as const) {
        for (const specials of [false, true]) {
          const a = matrix(m, k, "float64", layout, 1, specials);
          const b = matrix(k, n, "float64", "rows", 2, specials);
          if (n === 1) continue; // matrix times vector adds in lane order
          expectSameBits(
            dot(a, b).data,
            reference(a, b, "float64"),
            `${m}x${k}x${n} ${layout} specials ${specials}`
          );
        }
      }
    }
  });

  it("any strides and mixed dtypes give the bits of an ascending sum", () => {
    for (const [m, k, n] of [
      [5, 9, 7],
      [8, 15, 8],
      [13, 11, 1],
      [2, 30, 6],
      [17, 3, 19],
      [33, 20, 18],
    ] as const) {
      for (const [da, db] of [
        ["float64", "float64"],
        ["float32", "float32"],
        ["float32", "float64"],
        ["float64", "float32"],
      ] as const) {
        const dtype = da === "float32" && db === "float32" ? "float32" : "float64";
        for (const la of LAYOUTS) {
          for (const lb of LAYOUTS) {
            // From 1024 multiplications on, contiguous matrices of one dtype have kernels of their
            // own, which add in float32 or in lane order.
            const strided = [la, lb].some((l) => l === "gaps" || l === "steps");
            const ownKernel = da === db && !strided && !(la === "columns" && lb === "columns");
            if (m * k * n >= 1024 && ownKernel) continue;
            const a = matrix(m, k, da, la, 3, true);
            const b = matrix(k, n, db, lb, 4, true);
            const label = `${m}x${k}x${n} ${da} ${la} @ ${db} ${lb}`;
            expectSameBits(dot(a, b).data, reference(a, b, dtype), label);
          }
        }
      }
    }
  });

  it("float32 products of every shape are within the error of float32 sums", () => {
    for (const [m, k, n] of sizes) {
      const a = matrix(m, k, "float32", "rows", 5);
      const b = matrix(k, n, "float32", "rows", 6);
      const [x, y] = [a.data as Float32Array, b.data as Float32Array];
      const byColumns = matrix(m, k, "float32", "columns", 5).data as Float32Array;
      const transposed = matrix(k, n, "float32", "columns", 6).data as Float32Array;
      const expected = reference(a, b, "float64");
      for (const [layout, left, right] of [
        ["NN", x, y],
        ["TN", byColumns, y],
        ["NT", x, transposed],
      ] as const) {
        const out = new Float32Array(m * n);
        expect(simdGemm(layout, left, [0], right, [0], out, 0, m, k, n)).toBe(true);
        for (let i = 0; i < out.length; i++) {
          // |error| <= k * eps * sum(|a| * |b|), with |a| and |b| at most 10
          const error = Math.abs((out[i] ?? Number.NaN) - (expected[i] ?? 0));
          expect(error).toBeLessThanOrEqual(k * 2 ** -23 * k * 100);
        }
      }
    }
  });

  it("the kernels for x86 and for ARM give the same bits", () => {
    const larger: [number, number, number][] = [
      [33, 40, 37],
      [64, 64, 64],
      [18, 260, 257],
      [7, 300, 5],
    ];
    // The x86 loops can end after each of their eight terms.
    for (let k = 1; k <= 17; k++) larger.push([6, k, 11]);
    for (const [m, k, n] of [...sizes, ...larger]) {
      for (const dtype of ["float32", "float64"] as const) {
        for (const layout of ["NN", "TN", "NT"] as const) {
          const a = matrix(m, k, dtype, layout === "TN" ? "columns" : "rows", 5).data as FloatArray;
          const b = matrix(k, n, dtype, layout === "NT" ? "columns" : "rows", 6).data as FloatArray;
          const [few, many] = [true, false].map((registers) => {
            const out = make(dtype, m * n);
            withKernelRegisters(registers, () => {
              expect(simdGemm(layout, a, [0], b, [0], out, 0, m, k, n)).toBe(true);
            });
            return out;
          });
          expectSameBits(few, many as FloatArray, `${m}x${k}x${n} ${dtype} ${layout}`);
        }
      }
    }
  });

  it("does not write outside the result", () => {
    for (const [m, k, n] of sizes) {
      const x = matrix(m, k, "float64", "rows", 5).data as Float64Array;
      const y = matrix(k, n, "float64", "rows", 6).data as Float64Array;
      const out = new Float64Array(m * n + 8).fill(7);
      simdGemm("NN", x, [0], y, [0], out, 4, m, k, n);
      expect([...out.subarray(0, 4), ...out.subarray(m * n + 4)]).toEqual(Array(8).fill(7));
    }
  });

  it("packed products have the same bits", () => {
    // Rows of at least 1 KiB and a B of at least 512 KiB, with every kind of remainder
    for (const [m, k, n] of [
      [16, 512, 130],
      [19, 511, 129],
      [21, 400, 171],
      [18, 260, 256],
    ] as const) {
      for (const layout of ["rows", "columns", "gaps"] as const) {
        const a = matrix(m, k, "float64", layout, 7);
        const b = matrix(k, n, "float64", "rows", 8);
        expectSameBits(dot(a, b).data, reference(a, b, "float64"), `${m}x${k}x${n} ${layout}`);
      }
    }
  });
});

describe("batches of matrix products", () => {
  const batch = (shape: number[], dtype: FloatDType, seed: number): Tensor => {
    const data = make(
      dtype,
      shape.reduce((x, y) => x * y, 1)
    );
    for (let i = 0; i < data.length; i++) data[i] = element(i, 0, seed, false);
    return data instanceof Float32Array
      ? Tensor.fromTypedArray({ data, shape, dtype: "float32", device: "cpu" })
      : Tensor.fromTypedArray({ data, shape, dtype: "float64", device: "cpu" });
  };
  const at = (t: Tensor, index: number): Tensor => {
    const [rows = 0, cols = 0] = t.shape.slice(-2);
    const data = (t.data as FloatArray).slice(index * rows * cols, (index + 1) * rows * cols);
    return data instanceof Float32Array
      ? Tensor.fromTypedArray({ data, shape: [rows, cols], dtype: "float32", device: "cpu" })
      : Tensor.fromTypedArray({ data, shape: [rows, cols], dtype: "float64", device: "cpu" });
  };

  it("equal the products of the single matrices", () => {
    for (const dtype of ["float32", "float64"] as const) {
      for (const [count, m, k, n] of [
        [3, 2, 2, 2],
        [40, 5, 4, 3],
        [7, 16, 16, 16],
        [3, 9, 33, 17],
        // More than one part: a batch is copied 2 MiB at a time
        [40, 64, 64, 64],
      ] as const) {
        const a = batch([count, m, k], dtype, 1);
        const b = batch([count, k, n], dtype, 2);
        const one = batch([1, k, n], dtype, 3);
        const all = dot(a, b).data as FloatArray;
        const shared = dot(batch([1, m, k], dtype, 4), b).data as FloatArray;
        const sharedB = dot(a, one).data as FloatArray;
        for (let i = 0; i < count; i++) {
          const part = (data: FloatArray) => data.subarray(i * m * n, (i + 1) * m * n);
          const label = `${dtype} ${count}x${m}x${k}x${n}, matrix ${i}`;
          expectSameBits(part(all), dot(at(a, i), at(b, i)).data as FloatArray, label);
          const left = dot(at(batch([1, m, k], dtype, 4), 0), at(b, i)).data as FloatArray;
          expectSameBits(part(shared), left, `${label}, shared a`);
          // The shared B folds the batch into one larger product, so only float64 has fixed bits.
          if (dtype === "float64") {
            const right = dot(at(a, i), at(one, 0)).data as FloatArray;
            expectSameBits(part(sharedB), right, `${label}, shared b`);
          }
        }
      }
    }
  });

  it("only the matrix that overflows takes the TypeScript path", () => {
    const [count, size] = [5, 16];
    const a = batch([count, size, size], "float32", 1);
    const b = batch([count, size, size], "float32", 2);
    const clean = (dot(a, b).data as Float32Array).slice();
    const block = size * size;
    // 1e20 * 1e20 - 1e20 * 1e20 overflows in float32 and is 0 in float64.
    const [x, y] = [a.data as Float32Array, b.data as Float32Array];
    x.fill(0, 2 * block, 3 * block);
    y.fill(0, 2 * block, 3 * block);
    x[2 * block] = 1e20;
    x[2 * block + 1] = 1e20;
    y[2 * block] = 1e20;
    y[2 * block + size] = -1e20;
    const mixed = dot(a, b).data as Float32Array;
    expect(mixed.subarray(2 * block, 3 * block).every((v) => v === 0)).toBe(true);
    clean.fill(0, 2 * block, 3 * block);
    expectSameBits(mixed, clean, "batch with one overflow");
    // A NaN in the inputs of another matrix does not hide the overflow.
    x[4 * block] = Number.NaN;
    const withNaN = dot(a, b).data as Float32Array;
    expectSameBits(withNaN.subarray(0, 4 * block), clean.subarray(0, 4 * block), "NaN elsewhere");
    expect(Number.isNaN(withNaN[4 * block])).toBe(true);
  });
});

describe("overflow of large and narrow products", () => {
  it("a product of few terms is checked when its inputs are large", () => {
    // Two terms and a large result: the inputs are read first, and only then the result.
    const [m, k, n] = [64, 2, 64];
    const a = make("float32", m * k).fill(1e20);
    const b = make("float32", k * n);
    for (let j = 0; j < n; j++) {
      b[j] = 1e20;
      b[n + j] = -1e20;
    }
    const tensorOf = (data: FloatArray, shape: number[]) =>
      Tensor.fromTypedArray({ data: data as Float32Array, shape, dtype: "float32", device: "cpu" });
    const out = make("float32", m * n);
    expect(simdGemm("NN", a, [0], b, [0], out, 0, m, k, n)).toBe(false);
    const product = dot(tensorOf(a, [m, k]), tensorOf(b, [k, n])).data as Float32Array;
    expect(product.every((v) => v === 0)).toBe(true);
    a.fill(1);
    b.fill(1);
    expect(simdGemm("NN", a, [0], b, [0], out, 0, m, k, n)).toBe(true);
    expect(out.every((v) => v === 2)).toBe(true);
  });

  it("a large A copied in parts gives the same result as one copy", () => {
    // 3 MiB of A against one vector and against several
    const [m, k] = [787, 500];
    const a = matrix(m, k, "float64", "rows", 1);
    for (const n of [1, 5]) {
      const b = matrix(k, n, "float64", "columns", 2);
      const whole = dot(a, b).data as Float64Array;
      for (const row of [0, 261, 262, 524, 786]) {
        const x = (a.data as Float64Array).slice(row * k, (row + 1) * k);
        const one = new Float64Array(n);
        expect(simdGemmF64NT(x, 0, b.data as Float64Array, 0, one, 0, 1, k, n)).toBe(true);
        expectSameBits(whole.subarray(row * n, (row + 1) * n), one, `row ${row}, n ${n}`);
      }
      const plain = withCpuSimdDisabled(() => dot(a, b).data as Float64Array);
      for (let i = 0; i < plain.length; i++) {
        expect(Math.abs((whole[i] ?? 0) - (plain[i] ?? 0))).toBeLessThan(k * k * 100 * 2 ** -52);
      }
    }
  });

  it("an overflow in any part of a large A is found, and so is a NaN", () => {
    const [m, k] = [787, 500];
    const b = new Float64Array(k).fill(1);
    for (const row of [0, 300, 786]) {
      const a = new Float64Array(m * k).fill(1);
      a.set([1e308, -1e308, 1e308, -1e308], row * k);
      const out = new Float64Array(m);
      expect(simdGemmF64NT(a, 0, b, 0, out, 0, m, k, 1)).toBe(false);
      a[5] = Number.NaN;
      expect(simdGemmF64NT(a, 0, b, 0, out, 0, m, k, 1)).toBe(true);
      expect(Number.isNaN(out[0])).toBe(true);
    }
  });
});
