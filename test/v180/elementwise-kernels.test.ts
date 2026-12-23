import { describe, expect, it } from "vitest";
import { withCpuSimdDisabled } from "../../src/core/backend/cpu_simd";
import {
  add,
  addScalar,
  cbrt,
  clip,
  div,
  floorDiv,
  linspace,
  maximum,
  minimum,
  mod,
  mul,
  mulScalar,
  sign,
  slice,
  sub,
  Tensor,
  tensor,
  transpose,
} from "../../src/ndarray";

// The float32 kernels must give the same bits as the plain definitions, for every length around
// the switch to SIMD and for special values. `toEqual` tells -0 from 0 and accepts NaN for NaN.

const SPECIAL = [
  0,
  -0,
  1,
  -1,
  Number.NaN,
  Number.POSITIVE_INFINITY,
  Number.NEGATIVE_INFINITY,
  1.401298464324817e-45,
  -1.401298464324817e-45,
  1.1754943508222875e-38,
  3.4028234663852886e38,
  -3.4028234663852886e38,
  27,
  -64,
  0.1,
  -2.5,
].map(Math.fround);

/** Special values, whole numbers and values of every magnitude, in a fixed order. */
function samples(n: number, seed: number): Float32Array {
  let state = seed;
  const next = (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
  return Float32Array.from({ length: n }, (_, i) => {
    const u = next() - 0.5;
    if (i % 5 === 0) return SPECIAL[Math.floor(next() * SPECIAL.length)] as number;
    if (i % 5 === 1) return Math.trunc(u * 40);
    if (i % 5 === 2) return Math.trunc(u * 40) / 10;
    return u * 10 ** (i % 5 === 3 ? 2 : next() * 60 - 30);
  });
}

const LENGTHS = [1, 7, 100, 127, 128, 129, 130, 131, 255, 256, 257, 767, 768, 1000, 5003];
const values = (t: Tensor): number[] => Array.from(t.data as Float32Array).slice(0, t.size);
const rounded = (x: ArrayLike<number>, f: (v: number, i: number) => number): number[] =>
  Array.from(x, (v, i) => Math.fround(f(v, i)));

/** Python's `%` from the exact remainder. */
function pythonMod(a: number, b: number): number {
  if (b === 0) return Number.NaN;
  const m = a % b;
  if (m === 0) return b < 0 ? -0 : 0;
  return b < 0 !== m < 0 ? m + b : m;
}

describe("float32 kernels against their definitions", () => {
  it("sign maps both zeros to 0 and keeps NaN", () => {
    for (const n of LENGTHS) {
      const x = samples(n, n);
      const want = rounded(x, (v) => (v === 0 ? 0 : Math.sign(v)));
      expect(values(sign(tensor(x)))).toEqual(want);
    }
  });

  it("cbrt has the bits of Math.cbrt", () => {
    for (const n of LENGTHS) {
      const x = samples(n, n + 1);
      expect(values(cbrt(tensor(x)))).toEqual(rounded(x, Math.cbrt));
    }
  });

  it("mod is the exact remainder with the sign of the divisor", () => {
    for (const n of LENGTHS) {
      const x = samples(n, n + 2);
      const y = samples(n, 3 * n);
      const want = rounded(x, (v, i) => pythonMod(v, y[i] as number));
      expect(values(mod(tensor(x), tensor(y)))).toEqual(want);
    }
  });

  it("mod of multiples of the divisor is a zero with its sign", () => {
    const y = Float32Array.from({ length: 300 }, (_, i) => (i % 2 ? 0.1 : -0.7) * (i + 1));
    const x = y.map((v, i) => v * (1 << (i % 24)));
    const want = rounded(y, (v) => (v < 0 ? -0 : 0));
    expect(values(mod(tensor(x), tensor(y)))).toEqual(want);
  });

  it("dense mod and floorDiv agree with the broadcast loops", () => {
    const x = samples(400, 5);
    const y = samples(400, 6);
    const dense = [tensor(x).reshape([20, 20]), tensor(y).reshape([20, 20])] as const;
    const flipped = [
      transpose(transpose(dense[0])),
      transpose(dense[1].reshape([20, 20])),
    ] as const;
    const strided = transpose(tensor(values(flipped[1].reshape([400]))).reshape([20, 20]));
    for (const op of [mod, floorDiv]) {
      expect(values(op(flipped[0], strided).reshape([400]))).toEqual(
        values(op(dense[0], dense[1]).reshape([400]))
      );
    }
  });

  it("linspace has the bits of i * step + start", () => {
    for (const n of LENGTHS) {
      for (const endpoint of [true, false]) {
        const count = endpoint ? n - 1 : n;
        const step = count > 0 ? (5.3 - -2.7) / count : 0;
        const want = Array.from({ length: n }, (_, i) =>
          Math.fround(endpoint && n > 1 && i === n - 1 ? 5.3 : i * step - 2.7)
        );
        expect(values(linspace(-2.7, 5.3, n, endpoint))).toEqual(want);
      }
    }
  });
});

describe("operands that repeat", () => {
  const ops = [
    [add, (x: number, y: number) => x + y],
    [sub, (x: number, y: number) => x - y],
    [mul, (x: number, y: number) => x * y],
    [div, (x: number, y: number) => x / y],
  ] as const;

  for (const dtype of ["float32", "float64"] as const) {
    const to = dtype === "float32" ? Math.fround : (x: number): number => x;
    const make = (x: Float32Array, shape: number[]): Tensor =>
      tensor(Array.from(x), { dtype }).reshape(shape);

    it(`a scalar and a row repeat on either side in ${dtype}`, () => {
      for (const [rows, cols] of [
        [1, 5],
        [3, 7],
        [16, 16],
        [37, 11],
        [2, 501],
        [600, 1],
      ] as const) {
        const x = samples(rows * cols, rows).map((v) => (Number.isFinite(v) ? v : 1.5));
        const row = samples(cols, cols + 9).map((v) => (Number.isFinite(v) ? v : -3));
        for (const [op, f] of ops) {
          for (const [small, shape] of [
            [row, [cols]],
            [row, [1, cols]],
            [row.slice(0, 1), []],
            [row.slice(0, 1), [1]],
            [row.slice(0, 1), [1, 1]],
          ] as const) {
            const main = make(x, [rows, cols]);
            const other = make(small, [...shape]);
            const at = (i: number): number => small[i % small.length] as number;
            const right = op(main, other);
            const left = op(other, main);
            expect(right.shape).toEqual([rows, cols]);
            expect(left.shape).toEqual([rows, cols]);
            expect(right.dtype).toBe(dtype);
            expect(values(right)).toEqual(Array.from(x, (v, i) => to(f(v, at(i)))));
            expect(values(left)).toEqual(Array.from(x, (v, i) => to(f(at(i), v))));
          }
        }
      }
    });
  }

  it("a column, a strided row and shapes that do not repeat still broadcast", () => {
    const x = tensor(samples(600, 1).map((v) => (Number.isFinite(v) ? v : 2))).reshape([20, 30]);
    const column = slice(x, {}, { start: 0, end: 1 });
    const want = values(x).map((v, i) => Math.fround(v + (values(x)[i - (i % 30)] as number)));
    expect(values(add(x, column))).toEqual(want);
    const strided = slice(tensor(Float32Array.from({ length: 60 }, (_, i) => i)), { step: 2 });
    expect(values(add(x, strided))).toEqual(values(x).map((v, i) => Math.fround(v + 2 * (i % 30))));
    expect(add(tensor([[1], [2]]), tensor([1, 2, 3])).shape).toEqual([2, 3]);
    expect(add(tensor([[[1, 2]]]), tensor([1])).shape).toEqual([1, 1, 2]);
    expect(add(tensor([[1]]), tensor([1, 2, 3])).shape).toEqual([1, 3]);
    expect(() => add(x, tensor(new Float32Array(20)))).toThrow(/broadcast/i);
  });

  it("scalar operations match the loops without SIMD", () => {
    for (const n of LENGTHS) {
      const x = tensor(samples(n, n + 4));
      for (const run of [
        () => addScalar(x, 0.1),
        () => mulScalar(x, -1.7),
        () => clip(x, -0.5, 2),
        () => maximum(x, tensor(samples(n, 77))),
        () => minimum(x, tensor(samples(n, 78))),
      ]) {
        expect(values(run())).toEqual(values(withCpuSimdDisabled(run)));
      }
    }
  });
});

describe("tensors over a longer array", () => {
  it("elementwise operations read only the elements of the tensor", () => {
    // 1.7.0 threw a RangeError for add, sub, mul and div of such tensors.
    for (const dtype of ["float32", "float64"] as const) {
      const counting = Array.from({ length: 1000 }, (_, i) => i + 1);
      const data = dtype === "float32" ? Float32Array.from(counting) : Float64Array.from(counting);
      const x = Tensor.fromTypedArray({ data, shape: [500], dtype, device: "cpu" });
      const twice = Array.from({ length: 500 }, (_, i) => 2 * (i + 1));
      expect(values(add(x, x))).toEqual(twice);
      expect(add(x, x).data.length).toBe(500);
      expect(values(sub(x, x))).toEqual(new Array(500).fill(0));
      expect(values(div(x, x))).toEqual(new Array(500).fill(1));
      expect(values(mul(x, tensor(2, { dtype })))).toEqual(twice);
      expect(values(maximum(x, x))).toEqual(twice.map((v) => v / 2));
    }
  });
});
