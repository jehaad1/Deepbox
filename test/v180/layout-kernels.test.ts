import { describe, expect, it } from "vitest";
import {
  argmax,
  argmin,
  clone,
  flip,
  greater,
  isin,
  logicalAnd,
  logicalOr,
  logicalXor,
  nanargmax,
  slice,
  Tensor,
  tensor,
  transpose,
} from "../../src/ndarray";

const values = (t: Tensor): number[] => Array.from(t.data as Float32Array).slice(0, t.size);
const counting = (n: number, dtype: "float32" | "int32" | "uint8" | "float64" = "float32") =>
  tensor(
    Array.from({ length: n }, (_, i) => (dtype === "uint8" ? i % 251 : i)),
    { dtype }
  );

describe("copies of transposed matrices", () => {
  const want = (x: readonly number[], rows: number, cols: number): number[] =>
    Array.from(
      { length: rows * cols },
      (_, i) => x[(i % cols) * rows + Math.floor(i / cols)] ?? -1
    );

  it("clone, reshape and flatten hold every element at its place", () => {
    for (const [rows, cols] of [
      [16, 16],
      [17, 19],
      [4, 65],
      [66, 4],
      [3, 100],
      [101, 35],
      [2, 2],
    ] as const) {
      const x = Array.from({ length: rows * cols }, (_, i) => i + 0.5);
      const t = transpose(tensor(x).reshape([cols, rows]));
      expect(values(clone(t))).toEqual(want(x, rows, cols));
      expect(values(t.reshape([rows * cols]))).toEqual(want(x, rows, cols));
      expect(clone(t).shape).toEqual([rows, cols]);
    }
  });

  it("an offset, a padded matrix and other types give the same elements", () => {
    const all = counting(1000);
    const x = values(all).slice(100, 740);
    const shifted = transpose(slice(all, { start: 100, end: 740 }).reshape([20, 32]));
    expect(values(clone(shifted))).toEqual(want(x, 32, 20));
    const window = transpose(slice(all.reshape([25, 40]), {}, { start: 3, end: 35 }));
    expect(values(clone(window))).toEqual(
      Array.from({ length: 800 }, (_, i) => (i % 25) * 40 + 3 + Math.floor(i / 25))
    );
    for (const dtype of ["int32", "float64"] as const) {
      const t = transpose(counting(600, dtype).reshape([20, 30]));
      expect(values(clone(t))).toEqual(want(values(counting(600, dtype)), 30, 20));
    }
  });

  it("int32 values whose bits read as a float32 NaN stay exact", () => {
    const special = [0x7fa00001, -0x5fffff, 0x7f800000, -(2 ** 31), 2 ** 31 - 1, -1];
    const x = Array.from({ length: 17 * 19 }, (_, i) => special[i % 6] as number);
    const t = transpose(tensor(x, { dtype: "int32" }).reshape([19, 17]));
    expect(clone(t).data).toBeInstanceOf(Int32Array);
    expect(values(clone(t))).toEqual(want(x, 17, 19));
    expect(values(t.reshape([17 * 19]))).toEqual(want(x, 17, 19));
  });

  it("NaN and -0 keep their place", () => {
    const x = new Array<number>(400).fill(-0);
    x[21] = Number.NaN;
    const got = values(clone(transpose(tensor(x).reshape([20, 20]))));
    expect(got[21]).toBeNaN();
    expect(got.filter((v) => Object.is(v, -0)).length).toBe(399);
  });
});

describe("logical operations on bool tensors", () => {
  it("treat every byte other than 0 as true", () => {
    for (const n of [1, 255, 256, 257, 300, 1031]) {
      const bytes = (k: number): Uint8Array =>
        Uint8Array.from({ length: n }, (_, i) => ((i * k) % 3 === 0 ? 0 : (i * k) % 256));
      const [a, b] = [bytes(7), bytes(11)];
      const x = Tensor.fromTypedArray({ data: a, shape: [n], dtype: "bool", device: "cpu" });
      const y = Tensor.fromTypedArray({ data: b, shape: [n], dtype: "bool", device: "cpu" });
      const expected = (f: (p: boolean, q: boolean) => boolean): number[] =>
        Array.from(a, (v, i) => (f(v !== 0, b[i] !== 0) ? 1 : 0));
      expect(values(logicalAnd(x, y))).toEqual(expected((p, q) => p && q));
      expect(values(logicalOr(x, y))).toEqual(expected((p, q) => p || q));
      expect(values(logicalXor(x, y))).toEqual(expected((p, q) => p !== q));
      expect(logicalAnd(x, y).data.length).toBe(n);
    }
  });

  it("operands of the same size and another shape broadcast", () => {
    const mask = greater(counting(300), tensor(100));
    const got = logicalAnd(mask.reshape([300, 1]), mask.reshape([1, 300]));
    expect(got.shape).toEqual([300, 300]);
    expect(values(got).reduce((sum, v) => sum + v, 0)).toBe(199 * 199);
  });
});

describe("argmax and argmin of a whole tensor", () => {
  it("give the first of equal values, also for zeros of both signs", () => {
    const x = Array.from({ length: 700 }, (_, i) => ((i * 37) % 101) - 50);
    expect(argmax(tensor(x)).item()).toBe(x.indexOf(50));
    expect(argmin(tensor(x)).item()).toBe(x.indexOf(-50));
    const zeros = new Array<number>(300).fill(-0);
    zeros[200] = 0;
    expect(argmax(tensor(zeros)).item()).toBe(0);
    expect(argmin(tensor(zeros)).item()).toBe(0);
  });

  it("give the first NaN, which nanargmax skips", () => {
    const x = Array.from({ length: 700 }, (_, i) => i % 300);
    x[310] = Number.NaN;
    x[320] = Number.NaN;
    expect(argmax(tensor(x)).item()).toBe(310);
    expect(argmin(tensor(x)).item()).toBe(310);
    expect(nanargmax(tensor(x)).item()).toBe(299);
    expect(argmax(tensor(new Array(300).fill(Number.NEGATIVE_INFINITY))).item()).toBe(0);
  });
});

describe("flip and isin", () => {
  it("flipping every axis reverses the elements and leaves the input alone", () => {
    for (const dtype of ["float32", "float64", "int32", "uint8"] as const) {
      const x = counting(60, dtype);
      const want = values(x).reverse();
      expect(values(flip(x))).toEqual(want);
      expect(values(flip(x.reshape([3, 4, 5])))).toEqual(want);
      expect(values(flip(slice(x, { start: 10, end: 30 })))).toEqual(want.slice(30, 50));
      expect(values(x)).toEqual(want.reverse());
    }
    const small = tensor([
      [1, 2],
      [3, 4],
    ]);
    expect(values(flip(small, [1]))).toEqual([2, 1, 4, 3]);
  });

  it("flip does not reverse a Buffer in place", () => {
    const data = Buffer.from([1, 2, 3, 4]);
    const t = Tensor.fromTypedArray({ data, shape: [4], dtype: "uint8", device: "cpu" });
    expect(values(flip(t))).toEqual([4, 3, 2, 1]);
    expect([...data]).toEqual([1, 2, 3, 4]);
  });

  it("isin finds values in short and long lists and never NaN", () => {
    const x = tensor([-0, 1, 2.5, Number.NaN, 7, 9]);
    expect(values(isin(x, [0, 7, Number.NaN]))).toEqual([1, 0, 0, 0, 1, 0]);
    expect(values(isin(x, [0, 7, Number.NaN], true))).toEqual([0, 1, 1, 1, 0, 1]);
    const long = Array.from({ length: 20 }, (_, i) => i);
    expect(values(isin(x, long))).toEqual([1, 1, 0, 0, 1, 1]);
    expect(values(isin(x, []))).toEqual([0, 0, 0, 0, 0, 0]);
  });
});
