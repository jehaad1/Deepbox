import { describe, expect, it } from "vitest";
import { GradTensor, type Tensor, tensor } from "../../src/ndarray";
import {
  col2imGrad,
  concatGrad,
  dropout,
  im2col,
  logSoftmax,
  softmax,
  stackGrad,
  variance,
} from "../../src/ndarray/autograd";
import { setSeed } from "../../src/random";
import { gradcheck, leaf } from "./_gradcheck";

type Unary = readonly [name: string, f: (x: GradTensor) => GradTensor, map?: (v: number) => number];
const positive = (v: number): number => Math.abs(v) + 0.3;

const ELEMENTWISE: readonly Unary[] = [
  ["neg", (x) => x.neg()],
  ["abs", (x) => x.abs()],
  ["exp", (x) => x.exp()],
  ["expm1", (x) => x.expm1()],
  ["log", (x) => x.log(), positive],
  ["log1p", (x) => x.log1p(), positive],
  ["sqrt", (x) => x.sqrt(), positive],
  ["square", (x) => x.square()],
  ["pow 3", (x) => x.pow(3)],
  ["pow 0", (x) => x.pow(0)],
  ["pow -1.5", (x) => x.pow(-1.5), positive],
  ["sin", (x) => x.sin()],
  ["cos", (x) => x.cos()],
  ["tan", (x) => x.tan(), (v) => v / 2],
  ["tanh", (x) => x.tanh()],
  ["sigmoid", (x) => x.sigmoid()],
  ["relu", (x) => x.relu()],
  ["leakyRelu", (x) => x.leakyRelu(0.2)],
  ["elu", (x) => x.elu(1.3)],
  ["selu", (x) => x.selu()],
  ["gelu tanh", (x) => x.gelu("tanh")],
  ["gelu erf", (x) => x.gelu("none")],
  ["hardtanh", (x) => x.hardtanh(-0.7, 0.9)],
  ["tanhshrink", (x) => x.tanhshrink()],
  ["softplus", (x) => x.softplus()],
  ["logSigmoid", (x) => x.logSigmoid()],
  ["swish", (x) => x.swish()],
  ["mish", (x) => x.mish()],
  ["clip", (x) => x.clip(-0.8, 1.1)],
  ["clip below", (x) => x.clip(-0.8)],
  ["clip above", (x) => x.clip(undefined, 0.6)],
  ["floor", (x) => x.floor()],
  ["ceil", (x) => x.ceil()],
  ["round", (x) => x.round(1)],
  ["clone", (x) => x.clone()],
];

const SHAPED: readonly Unary[] = [
  ["sum", (x) => x.sum()],
  ["sum axis", (x) => x.sum(1)],
  ["sum axes", (x) => x.sum([0, 2])],
  ["sum axes keepdims", (x) => x.sum([0, -1], true)],
  ["mean", (x) => x.mean()],
  ["mean axis", (x) => x.mean(-1)],
  ["mean axes keepdims", (x) => x.mean([1, 2], true)],
  ["max", (x) => x.max()],
  ["max axis", (x) => x.max(0)],
  ["max axes", (x) => x.max([1, 2], true)],
  ["min", (x) => x.min()],
  ["min axis", (x) => x.min(-1, true)],
  ["prod", (x) => x.prod()],
  ["prod axis", (x) => x.prod(1)],
  ["prod axes", (x) => x.prod([0, 2], true)],
  ["var", (x) => x.var()],
  ["var axis", (x) => x.var(1, false, 1)],
  ["std", (x) => x.std()],
  ["std axes", (x) => x.std([0, 2], true, 1)],
  ["variance", (x) => variance(x, 1)],
  ["variance of all", (x) => variance(x)],
  ["cumsum", (x) => x.cumsum()],
  ["cumsum axis", (x) => x.cumsum(1)],
  ["softmax", (x) => x.softmax()],
  ["softmax axis", (x) => softmax(x, 0)],
  ["logSoftmax", (x) => x.logSoftmax()],
  ["logSoftmax axis", (x) => logSoftmax(x, 1)],
  ["sort", (x) => x.sort(1)],
  ["sort descending", (x) => x.sort(0, true)],
  ["flip", (x) => x.flip()],
  ["flip axis", (x) => x.flip(1)],
  ["reshape", (x) => x.reshape([4, 6])],
  ["flatten", (x) => x.flatten()],
  ["view", (x) => x.view([6, 4])],
  ["overlapping view", (x) => x.view([6, 4], [3, 1], 2)],
  ["transpose", (x) => x.transpose()],
  ["transpose axes", (x) => x.transpose([-1, 0, 1])],
  ["reshape of a transpose", (x) => x.transpose().reshape([3, 8]).tanh()],
  ["T", (x) => x.T],
  ["squeeze", (x) => x.reshape([2, 1, 3, 4]).squeeze(1)],
  ["unsqueeze", (x) => x.unsqueeze(1)],
  ["slice", (x) => x.slice({}, { start: 1 }, { start: 3, end: 0, step: -1 })],
  ["slice index", (x) => x.slice(-1, {}, { step: 2 })],
  ["gather", (x) => x.gather(tensor([2, 0, 2], { dtype: "int32" }), 1)],
  ["astype", (x) => x.astype("float64")],
  [
    "dropout",
    (x) => {
      setSeed(3);
      return dropout(x, 0.4);
    },
  ],
];

type Binary = readonly [name: string, f: (a: GradTensor, b: GradTensor) => GradTensor];
const BINARY: readonly Binary[] = [
  ["add", (a, b) => a.add(b)],
  ["sub", (a, b) => a.sub(b)],
  ["mul", (a, b) => a.mul(b)],
  ["div", (a, b) => a.div(b)],
  ["pow", (a, b) => a.pow(b)],
  ["maximum", (a, b) => a.maximum(b)],
  ["minimum", (a, b) => a.minimum(b)],
  ["where", (a, b) => GradTensor.where(a.gt(1.1), a, b)],
];

describe("gradients of tensor operations against central differences", () => {
  for (const [name, f, map] of ELEMENTWISE) {
    it(name, () => {
      const x = leaf([3, 5], 1, map);
      gradcheck(() => f(x), [x]);
      // A strided input: the graph starts at a leaf and passes through a transpose.
      gradcheck(() => f(x.transpose()), [x]);
    });
  }

  for (const [name, f] of SHAPED) {
    it(name, () => {
      const x = leaf([2, 3, 4], 2);
      gradcheck(() => f(x), [x]);
      if (name.endsWith("view")) return;
      const y = leaf([4, 3, 2], 4);
      gradcheck(() => f(y.transpose()), [y]);
    });
  }

  it.each([...BINARY])("%s with every kind of broadcasting", (_, f) => {
    const shapes: ReadonlyArray<readonly [readonly number[], readonly number[]]> = [
      [
        [2, 3, 2],
        [2, 3, 2],
      ],
      [[2, 3, 2], []],
      [[], [2, 3]],
      [[2, 3, 2], [2]],
      [[1], [4]],
      [
        [3, 1],
        [2, 1, 4],
      ],
      [
        [2, 1, 2],
        [1, 3, 1],
      ],
    ];
    for (const [sa, sb] of shapes) {
      const a = leaf(sa, 5, positive);
      const b = leaf(sb, 6, positive);
      gradcheck(() => f(a, b), [a, b]);
    }
    const a = leaf([4, 3], 5, positive);
    const b = leaf([3, 4], 6, positive);
    gradcheck(() => f(a.transpose(), b), [a, b]);
    // Both operands are the same node.
    gradcheck(() => f(a.add(1), a.add(1)), [a], { tolerance: 1e-6 });
  });

  it("matmul with vectors, batches and broadcast batches", () => {
    const shapes: ReadonlyArray<readonly [readonly number[], readonly number[]]> = [
      [
        [3, 4],
        [4, 2],
      ],
      [[4], [4]],
      [[4], [4, 3]],
      [[3, 4], [4]],
      [
        [2, 3, 4],
        [2, 4, 2],
      ],
      [
        [2, 3, 4],
        [4, 2],
      ],
      [
        [3, 4],
        [2, 4, 2],
      ],
      [
        [2, 1, 3, 4],
        [3, 4, 2],
      ],
      [[4], [2, 4, 3]],
      [[2, 3, 4], [4]],
    ];
    for (const [sa, sb] of shapes) {
      const a = leaf(sa, 8);
      const b = leaf(sb, 9);
      gradcheck(() => a.matmul(b), [a, b]);
      gradcheck(() => a.dot(b), [a, b]);
    }
    const square = leaf([3, 3], 10);
    gradcheck(() => square.matmul(square).matmul(square.T), [square]);
  });

  it("stack, concat, im2col and col2im", () => {
    const a = leaf([2, 3], 1);
    const b = leaf([2, 3], 2);
    const c = leaf([2, 2], 3);
    gradcheck(() => stackGrad([a, b, a]), [a, b]);
    gradcheck(() => concatGrad([a, c, a], -1), [a, c]);
    gradcheck(() => concatGrad([a.transpose(), b.transpose()], 0), [a, b]);
    const image = leaf([1, 2, 4, 5], 4);
    gradcheck(() => im2col(image, [2, 3], [1, 2], [1, 0]), [image]);
    const columns = im2col(image, [2, 2], [2, 1], [0, 1]).shape;
    const cols = leaf(columns, 5);
    gradcheck(() => col2imGrad(cols, [1, 2, 4, 5], [2, 2], [2, 1], [0, 1]), [cols]);
  });

  it("nodes that are used several times add up all their contributions", () => {
    const x = leaf([3, 3], 11);
    gradcheck(() => {
      const y = x.tanh();
      const z = y.mul(y).add(y).sub(x.mul(y));
      return z.matmul(y).add(z.sum(0)).mul(z);
    }, [x]);
    gradcheck(() => {
      const y = x.reshape([9]).mul(2);
      return y
        .slice({ end: 6 })
        .add(y.slice({ start: 3 }))
        .mul(y.view([9], [0], 4).slice({ end: 6 }));
    }, [x]);
  });
});

describe("documented subgradients at kinks", () => {
  const at = (values: number[], f: (x: GradTensor) => GradTensor): unknown => {
    const x = GradTensor.fromTensor(tensor(values, { dtype: "float64" }), { requiresGrad: true });
    f(x).sum().backward();
    return (x.grad as Tensor).toArray();
  };

  it.each<readonly [string, (x: GradTensor) => GradTensor, number[], number[]]>([
    ["abs", (x) => x.abs(), [0, -0], [0, 0]],
    ["relu", (x) => x.relu(), [0, -0], [0, 0]],
    ["leakyRelu", (x) => x.leakyRelu(0.2), [0], [0.2]],
    ["elu", (x) => x.elu(1.5), [0], [1.5]],
    ["hardtanh", (x) => x.hardtanh(), [-1, 1], [0, 0]],
    ["clip", (x) => x.clip(-1, 1), [-1, 1, 2], [1, 1, 0]],
    ["maximum of equal numbers", (x) => x.maximum(3), [3], [0.5]],
    ["minimum of equal numbers", (x) => x.minimum(3), [3], [0.5]],
    ["max with ties", (x) => x.max(), [2, 1, 2], [0.5, 0, 0.5]],
    ["min with ties", (x) => x.min(0), [1, 1, 2], [0.5, 0.5, 0]],
    ["std without spread", (x) => x.std(), [2, 2, 2], [0, 0, 0]],
    ["prod with one zero", (x) => x.prod(), [2, 0, 3], [0, 6, 0]],
    ["prod with two zeros", (x) => x.prod(), [0, 0, 3], [0, 0, 0]],
    ["pow 1 at zero", (x) => x.pow(1), [0], [1]],
    ["pow 2 at zero", (x) => x.pow(2), [0], [0]],
  ])("%s", (_, f, x, expected) => {
    expect((at(x, f) as number[]).map((g) => g + 0)).toEqual(expected);
  });
});
