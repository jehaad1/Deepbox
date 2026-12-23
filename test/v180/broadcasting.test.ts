import { describe, expect, it } from "vitest";
import {
  add,
  arrayEqual,
  atan2,
  div,
  equal,
  flip,
  floorDiv,
  gcd,
  greater,
  greaterEqual,
  isclose,
  less,
  lessEqual,
  logicalAnd,
  logicalOr,
  logicalXor,
  maximum,
  minimum,
  mod,
  mul,
  notEqual,
  pow,
  slice,
  sub,
  Tensor,
  tensor,
  transpose,
  where,
} from "../../src/ndarray";

// Every way to broadcast must give what the same operation gives element by element. The
// expected values come from a plain loop over coordinates, not from another path in the library.

type NumberDType = "float32" | "float64" | "int32";
const DTYPES: readonly NumberDType[] = ["float32", "float64", "int32"];

const SPECIAL = [
  0,
  -0,
  1,
  -1,
  Number.NaN,
  Number.POSITIVE_INFINITY,
  Number.NEGATIVE_INFINITY,
  0.1,
  -2.5,
  3e38,
];
const INTEGERS = [0, 1, -1, 2 ** 31 - 1, -(2 ** 31), 46341, 65536, 7, -7, 3];

const sizeOf = (shape: readonly number[]): number => shape.reduce((n, d) => n * d, 1);

function sample(n: number, dtype: NumberDType, seed: number): number[] {
  const list = dtype === "int32" ? INTEGERS : SPECIAL;
  return Array.from({ length: n }, (_, i) => {
    const k = (i * 7 + seed * 3) % 23;
    return k < list.length ? (list[k] as number) : ((i * 37 + seed) % 41) - 20;
  });
}

const store = (x: number, dtype: string): number =>
  dtype === "float32" ? Math.fround(x) : dtype === "int32" ? x | 0 : x;

/** Pairs of shapes, with scalars and axes of size 1 in every position. */
const SHAPES: ReadonlyArray<readonly [readonly number[], readonly number[]]> = [
  [[], [7]],
  [[], [300]],
  [[1], [300]],
  [
    [1, 1],
    [20, 30],
  ],
  [[1], [2, 3, 4]],
  [[10], [10, 10]],
  [[30], [20, 30]],
  [
    [1, 30],
    [20, 30],
  ],
  [
    [20, 1],
    [20, 30],
  ],
  [
    [20, 1],
    [1, 30],
  ],
  [
    [10, 1],
    [1, 10],
  ],
  [[300, 1], [300]],
  [
    [5, 1, 7],
    [5, 6, 7],
  ],
  [
    [1, 6, 1],
    [5, 1, 7],
  ],
  [
    [5, 6, 1],
    [6, 7],
  ],
  [
    [2, 1, 3, 1],
    [4, 1, 5],
  ],
  [
    [9, 11],
    [9, 11],
  ],
];

function broadcastShape(a: readonly number[], b: readonly number[]): number[] {
  const rank = Math.max(a.length, b.length);
  return Array.from({ length: rank }, (_, d) => {
    const x = a[a.length - rank + d] ?? 1;
    return x === 1 ? (b[b.length - rank + d] ?? 1) : x;
  });
}

/** The element of dense `values` that element `flat` of `shape` reads. */
function pick(
  values: readonly number[],
  own: readonly number[],
  shape: readonly number[],
  flat: number
): number {
  let rest = flat;
  let index = 0;
  let step = 1;
  for (let d = shape.length - 1; d >= 0; d--) {
    const at = rest % (shape[d] as number);
    rest = Math.floor(rest / (shape[d] as number));
    const dim = own[own.length - shape.length + d];
    if (dim === undefined) continue;
    if (dim !== 1) index += at * step;
    step *= dim;
  }
  return values[index] as number;
}

type Layout = "dense" | "offset" | "step" | "transposed";
const LAYOUTS: readonly Layout[] = ["dense", "offset", "step", "transposed"];

/** A tensor with these elements, stored in the given way. */
function make(
  values: readonly number[],
  shape: readonly number[],
  dtype: "bool" | NumberDType,
  layout: Layout
): Tensor {
  if (layout === "offset") {
    const all = tensor([5, 5, 5, ...values, 5], { dtype });
    return slice(all, { start: 3, end: 3 + values.length }).reshape([...shape]);
  }
  if (layout === "step" && shape.length > 0) {
    // Every second element of the last axis of a wider tensor.
    const wide = values.flatMap((v) => [v, 9]);
    const last = shape.length - 1;
    const t = tensor(wide, { dtype }).reshape(shape.map((d, i) => (i === last ? 2 * d : d)));
    return slice(t, ...shape.map((_, i) => (i === last ? { step: 2 } : {})));
  }
  if (layout === "transposed" && shape.length > 1) {
    const reversed = [...shape].reverse();
    const n = values.length;
    const out = Array.from({ length: n }, (_, flat) => {
      let rest = flat;
      let index = 0;
      const at = reversed.map(() => 0);
      for (let d = reversed.length - 1; d >= 0; d--) {
        at[d] = rest % (reversed[d] as number);
        rest = Math.floor(rest / (reversed[d] as number));
      }
      for (let d = 0; d < shape.length; d++) {
        index = index * (shape[d] as number) + (at[shape.length - 1 - d] as number);
      }
      return values[index] as number;
    });
    return transpose(tensor(out, { dtype }).reshape(reversed));
  }
  return tensor([...values], { dtype }).reshape([...shape]);
}

const elements = (t: Tensor): number[] => {
  expect(t.data.length).toBe(t.size);
  return Array.from(t.data as Float64Array);
};

function pythonMod(a: number, b: number): number {
  if (b === 0) return Number.NaN;
  const m = a % b;
  if (m === 0) return b < 0 || Object.is(b, -0) ? -0 : 0;
  return b < 0 !== m < 0 ? m + b : m;
}

type Op = readonly [
  name: string,
  op: (a: Tensor, b: Tensor) => Tensor,
  f: (x: number, y: number, dtype: NumberDType) => number,
  result: "same" | "bool" | "float",
];

const OPS: readonly Op[] = [
  ["add", add, (x, y) => x + y, "same"],
  ["sub", sub, (x, y) => x - y, "same"],
  ["mul", mul, (x, y, dtype) => (dtype === "int32" ? Math.imul(x, y) : x * y), "same"],
  ["div", div, (x, y) => x / y, "float"],
  ["maximum", maximum, (x, y) => Math.max(x, y), "same"],
  ["minimum", minimum, (x, y) => Math.min(x, y), "same"],
  ["mod", mod, (x, y, dtype) => (dtype === "int32" && y === 0 ? 0 : pythonMod(x, y)), "same"],
  ["equal", equal, (x, y) => (x === y ? 1 : 0), "bool"],
  ["notEqual", notEqual, (x, y) => (x !== y ? 1 : 0), "bool"],
  ["greater", greater, (x, y) => (x > y ? 1 : 0), "bool"],
  ["greaterEqual", greaterEqual, (x, y) => (x >= y ? 1 : 0), "bool"],
  ["less", less, (x, y) => (x < y ? 1 : 0), "bool"],
  ["lessEqual", lessEqual, (x, y) => (x <= y ? 1 : 0), "bool"],
  ["logicalAnd", logicalAnd, (x, y) => (x !== 0 && y !== 0 ? 1 : 0), "bool"],
  ["logicalOr", logicalOr, (x, y) => (x !== 0 || y !== 0 ? 1 : 0), "bool"],
  ["logicalXor", logicalXor, (x, y) => ((x !== 0) !== (y !== 0) ? 1 : 0), "bool"],
];

describe("binary operations over every kind of broadcasting", () => {
  for (const [name, op, f, result] of OPS) {
    it(name, () => {
      for (const dtype of DTYPES) {
        for (const [i, [small, large]] of SHAPES.entries()) {
          const layout = LAYOUTS[i % 4] as Layout;
          const other = LAYOUTS[(i + 1 + DTYPES.indexOf(dtype)) % 4] as Layout;
          for (const [aShape, bShape] of [
            [small, large],
            [large, small],
          ] as const) {
            const x = sample(sizeOf(aShape), dtype, 1).map((v) => store(v, dtype));
            const y = sample(sizeOf(bShape), dtype, 2).map((v) => store(v, dtype));
            const shape = broadcastShape(aShape, bShape);
            const outDtype =
              result === "bool"
                ? "bool"
                : result === "float" && dtype === "int32"
                  ? "float32"
                  : dtype;
            const want = Array.from({ length: sizeOf(shape) }, (_, k) => {
              const v = f(pick(x, aShape, shape, k), pick(y, bShape, shape, k), dtype);
              return store(v, outDtype);
            });
            const got = op(make(x, aShape, dtype, layout), make(y, bShape, dtype, other));
            expect(got.shape).toEqual(shape);
            expect(got.dtype).toBe(outDtype);
            expect(elements(got)).toEqual(want);
          }
        }
      }
    });
  }

  it("pow, floorDiv, atan2, isclose and gcd match the call for each element", () => {
    const x = tensor(sample(20, "float64", 3), { dtype: "float64" }).reshape([4, 5]);
    const row = tensor([2, -1, 0.5, 0, 3], { dtype: "float64" });
    const column = slice(x, {}, { start: 1, end: 2 });
    for (const op of [pow, floorDiv, atan2, isclose]) {
      for (const b of [
        row,
        column,
        tensor(2, { dtype: "float64" }),
        tensor([[2]], { dtype: "float64" }),
      ]) {
        const got = elements(op(x, b));
        const bShape = b.shape;
        const bValues = Array.from({ length: b.size }, (_, i) => Number(b.reshape([b.size]).at(i)));
        const want = got.map((_, k) => {
          const xv = tensor([pick(elements(x), [4, 5], [4, 5], k)], { dtype: "float64" });
          const bv = tensor([pick(bValues, bShape, [4, 5], k)], { dtype: "float64" });
          return Number(op(xv, bv).at(0));
        });
        expect(got).toEqual(want);
      }
    }
    const n = tensor([[12], [18]], { dtype: "int32" });
    expect(elements(gcd(n, tensor([8, 9, 6], { dtype: "int32" })))).toEqual([4, 3, 6, 2, 9, 6]);
  });

  it("bool operands add as OR and any other byte than 0 is true", () => {
    const mask = make([1, 0, 1, 0, 0, 1], [2, 3], "bool", "dense");
    const column = make([0, 1], [2, 1], "bool", "dense");
    expect(add(mask, column).dtype).toBe("bool");
    expect(elements(add(mask, column))).toEqual([1, 0, 1, 1, 1, 1]);
    expect(elements(mul(mask, column))).toEqual([0, 0, 0, 0, 0, 1]);
    const long = make(
      sample(300, "int32", 1).map((v) => (v > 0 ? 1 : 0)),
      [300],
      "bool",
      "dense"
    );
    const yes = tensor(1, { dtype: "bool" });
    expect(elements(logicalXor(long, yes))).toEqual(elements(long).map((v) => 1 - v));
    expect(elements(logicalXor(yes, long))).toEqual(elements(long).map((v) => 1 - v));
  });

  it("int64 operands broadcast exactly", () => {
    const data = BigInt64Array.of(2n ** 53n + 1n, -3n);
    const x = Tensor.fromTypedArray({ data, shape: [2, 1], dtype: "int64", device: "cpu" });
    const y = tensor([1, 2, 3], { dtype: "int64" });
    expect(Array.from(add(x, y).data as BigInt64Array)).toEqual([
      2n ** 53n + 2n,
      2n ** 53n + 3n,
      2n ** 53n + 4n,
      -2n,
      -1n,
      0n,
    ]);
    expect(Array.from(mul(y, x).data as BigInt64Array)[2]).toBe(3n * (2n ** 53n + 1n));
    expect(elements(greater(x, y))).toEqual([1, 1, 1, 0, 0, 0]);
  });

  it("shapes that do not fit give the ShapeError of 1.7.0", () => {
    const a = tensor(new Float32Array(600)).reshape([20, 30]);
    for (const op of [add, mul, maximum, mod, equal, logicalAnd, atan2]) {
      expect(() => op(a, tensor(new Float32Array(20)))).toThrow(/broadcast/i);
      expect(() => op(tensor(new Float32Array(299)), tensor(new Float32Array(300)))).toThrow(
        /broadcast/i
      );
    }
    for (const op of [add, less, logicalOr]) {
      const empty = op(tensor(new Float32Array(0)).reshape([0, 3]), tensor([1, 2, 3]));
      expect(empty.shape).toEqual([0, 3]);
      expect(empty.size).toBe(0);
    }
  });
});

describe("where over every kind of broadcasting", () => {
  it("selects by the condition with any operand smaller than the result", () => {
    const triples = [
      [[300], [300], []],
      [[300], [], [300]],
      [[300], [1], [1]],
      [[], [300], [300]],
      [[20, 30], [20, 30], [30]],
      [
        [20, 1],
        [20, 30],
        [1, 30],
      ],
      [[20, 30], [], [20, 1]],
      [[3], [2, 3], [2, 1]],
      [
        [1, 30],
        [20, 1],
        [20, 30],
      ],
      [
        [9, 11],
        [9, 11],
        [9, 11],
      ],
    ] as const;
    for (const dtype of DTYPES) {
      for (const condition of ["bool", "float32", "int32"] as const) {
        for (const [i, [cShape, xShape, yShape]] of triples.entries()) {
          const shape = broadcastShape(broadcastShape(cShape, xShape), yShape);
          const c = sample(sizeOf(cShape), "int32", 5).map((v) => (v > 0 ? 1 : 0));
          const x = sample(sizeOf(xShape), dtype, 6).map((v) => store(v, dtype));
          const y = sample(sizeOf(yShape), dtype, 7).map((v) => store(v, dtype));
          const got = where(
            make(c, cShape, condition, LAYOUTS[i % 4] as Layout),
            make(x, xShape, dtype, LAYOUTS[(i + 1) % 4] as Layout),
            make(y, yShape, dtype, LAYOUTS[(i + 3) % 4] as Layout)
          );
          expect(got.shape).toEqual(shape);
          expect(got.dtype).toBe(dtype);
          expect(elements(got)).toEqual(
            Array.from({ length: sizeOf(shape) }, (_, k) =>
              pick(c, cShape, shape, k) !== 0
                ? pick(x, xShape, shape, k)
                : pick(y, yShape, shape, k)
            )
          );
        }
      }
    }
  });

  it("gives results of equal shapes a shape array of their own", () => {
    const a = tensor([
      [1, 2],
      [3, 4],
    ]);
    const mask = greater(a, a);
    for (const f of [equal, greater, less, logicalAnd, logicalOr, floorDiv, mod]) {
      expect(f(a, a).shape).not.toBe(a.shape);
    }
    expect(logicalXor(mask, mask).shape).not.toBe(mask.shape);
    expect(where(mask, a, a).shape).not.toBe(a.shape);
    expect(flip(a).shape).not.toBe(a.shape);
  });

  it("combines numbers with a scalar truth value on either side", () => {
    const values = [0, -0, 1, -3, Number.NaN, 0.5];
    const x = tensor(values, { dtype: "float64" });
    const truth = values.map((v) => v !== 0);
    const bits = (list: readonly boolean[]): number[] => list.map(Number);
    for (const s of [0, -0, 2, Number.NaN]) {
      const scalar = tensor(s, { dtype: "float64" });
      const on = s !== 0;
      for (const swap of [false, true]) {
        const [a, b] = swap ? [scalar, x] : [x, scalar];
        expect(elements(logicalAnd(a, b))).toEqual(bits(truth.map((t) => t && on)));
        expect(elements(logicalOr(a, b))).toEqual(bits(truth.map((t) => t || on)));
        expect(elements(logicalXor(a, b))).toEqual(bits(truth.map((t) => t !== on)));
      }
    }
  });

  it("calls a value that is not a tensor unequal", () => {
    const other: unknown = [1, 2];
    expect(arrayEqual(tensor([1, 2]), other as Tensor)).toBe(false);
  });
});
