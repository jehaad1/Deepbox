import { describe, expect, it } from "vitest";
import { GradTensor, type Tensor, tensor } from "../../src/ndarray";
import * as nn from "../../src/nn";
import { gradcheck, leaf } from "./_gradcheck";

const REDUCTIONS = ["mean", "sum", "none"] as const;
const probability = (v: number): number => 1 / (1 + Math.exp(-v));
const positive = (v: number): number => Math.abs(v) + 0.2;
const classes = (ids: readonly number[] | readonly number[][]): Tensor =>
  tensor(ids as number[], { dtype: "int32" });

describe("gradients of losses against central differences", () => {
  it.each(REDUCTIONS)("losses of two tensors, reduction %s", (reduction) => {
    const a = leaf([3, 4], 1);
    const b = leaf([3, 4], 2);
    const p = leaf([3, 4], 1, probability);
    const q = leaf([3, 4], 2, probability);
    gradcheck(() => nn.mseLoss(a, b, reduction), [a, b]);
    gradcheck(() => nn.maeLoss(a, b, reduction), [a, b]);
    gradcheck(() => nn.huberLoss(a, b, 0.8, reduction), [a, b]);
    gradcheck(() => nn.smoothL1Loss(a, b, 0.7, reduction), [a, b]);
    gradcheck(() => nn.smoothL1Loss(a, b, 0, reduction), [a, b]);
    gradcheck(() => nn.binaryCrossEntropyLoss(p, q, reduction), [p, q]);
    gradcheck(() => nn.klDivLoss(a, q.tensor, reduction), [a]);
    gradcheck(() => nn.klDivLoss(a, b.tensor, reduction, true), [a]);
  });

  it("rmseLoss and klDivLoss with batchmean", () => {
    const a = leaf([3, 4], 1);
    const b = leaf([3, 4], 2);
    gradcheck(() => nn.rmseLoss(a, b), [a, b]);
    gradcheck(() => nn.klDivLoss(a, b.tensor, "batchmean", true), [a]);
  });

  it.each(REDUCTIONS)("classification, reduction %s", (reduction) => {
    const logits = leaf([4, 3], 3);
    const target = classes([2, 0, 1, 2]);
    const weight = tensor([0.5, 2, 1.5], { dtype: "float64" });
    for (const options of [
      {},
      { weight },
      { ignoreIndex: 0 },
      { labelSmoothing: 0.2 },
      { weight, ignoreIndex: 2, labelSmoothing: 0.1 },
    ]) {
      gradcheck(() => nn.crossEntropyLoss(logits, target, { ...options, reduction }), [logits]);
    }
    const soft = leaf([4, 3], 4, probability);
    gradcheck(() => nn.crossEntropyLoss(logits, soft, { reduction }), [logits, soft]);
    gradcheck(() => nn.crossEntropyLoss(logits, soft, { reduction, weight }), [logits, soft]);
    gradcheck(() => nn.nllLoss(logits, target, { reduction, weight, ignoreIndex: 1 }), [logits]);

    const image = leaf([2, 3, 2], 5);
    const labels = classes([
      [0, 2],
      [1, 1],
    ]);
    gradcheck(() => nn.crossEntropyLoss(image, labels, { reduction, weight }), [image]);

    const targets = leaf([4, 3], 6, probability);
    for (const posWeight of [undefined, 2.5, weight]) {
      const options = posWeight === undefined ? { reduction } : { reduction, posWeight };
      gradcheck(
        () => nn.binaryCrossEntropyWithLogitsLoss(logits, targets, options),
        [logits, targets]
      );
    }
  });

  it.each(REDUCTIONS)("distance and ranking losses, reduction %s", (reduction) => {
    const a = leaf([4, 3], 1);
    const b = leaf([4, 3], 2);
    const c = leaf([4, 3], 3);
    const sign = tensor([1, -1, 1, -1], { dtype: "float64" });
    gradcheck(() => nn.cosineEmbeddingLoss(a, b, sign, -0.9, reduction), [a, b]);
    for (const options of [{}, { p: 1 }, { p: 3 }, { swap: true }]) {
      gradcheck(
        () => nn.tripletMarginLoss(a, b, c, { ...options, margin: 4, reduction }),
        [a, b, c]
      );
    }
    const x = leaf([5], 4);
    const y = leaf([5], 5);
    const order = tensor([1, -1, 1, 1, -1], { dtype: "float64" });
    gradcheck(() => nn.marginRankingLoss(x, y, order, 0.3, reduction), [x, y]);
  });

  it.each(REDUCTIONS)("likelihood losses, reduction %s", (reduction) => {
    const a = leaf([3, 2], 1);
    const rate = leaf([3, 2], 1, positive);
    const b = leaf([3, 2], 2, positive);
    const spread = leaf([3, 2], 3, positive);
    for (const full of [false, true]) {
      gradcheck(() => nn.gaussianNLLLoss(a, b, spread, { full, reduction }), [a, b, spread]);
      gradcheck(() => nn.poissonNLLLoss(a, b, { reduction }), [a, b]);
      gradcheck(() => nn.poissonNLLLoss(rate, b, { logInput: false, reduction }), [rate, b]);
    }
  });

  it.each(REDUCTIONS)("ctcLoss, reduction %s", (reduction) => {
    const logits = leaf([6, 2, 4], 1);
    const targets = classes([
      [1, 2, 2],
      [3, 1, 0],
    ]);
    gradcheck(
      () =>
        nn.ctcLoss(logits.logSoftmax(2), targets, classes([6, 5]), classes([3, 2]), {
          reduction,
        }) as GradTensor,
      [logits]
    );
  });

  it("a column of predictions and a flat target give gradients in the shape of each input", () => {
    const column = leaf([4, 1], 1, probability);
    const flat = leaf([4], 2, probability);
    const flatFirst = leaf([4], 3, probability);
    const columnTarget = leaf([4, 1], 4, probability);
    for (const loss of [nn.mseLoss, nn.maeLoss, nn.binaryCrossEntropyLoss]) {
      gradcheck(() => loss(column, flat), [column, flat]);
      gradcheck(() => loss(flatFirst, columnTarget), [flatFirst, columnTarget]);
    }
    // The target of klDivLoss is a constant. Its backward pass failed for these shapes before.
    for (const reduction of [...REDUCTIONS, "batchmean"] as const) {
      gradcheck(() => nn.klDivLoss(column, flat.tensor, reduction), [column]);
      gradcheck(() => nn.klDivLoss(flatFirst, columnTarget.tensor, reduction), [flatFirst]);
    }
  });

  it("subgradients at kinks", () => {
    const grad = (f: (x: GradTensor) => GradTensor, at: number[]): unknown => {
      const x = GradTensor.fromTensor(tensor(at, { dtype: "float64" }), { requiresGrad: true });
      f(x).backward();
      return (x.grad as Tensor).toArray();
    };
    const zero = tensor([0, 0, 0], { dtype: "float64" });
    expect(grad((x) => nn.maeLoss(x, zero, "sum"), [0, 2, -2])).toEqual([0, 1, -1]);
    expect(grad((x) => nn.huberLoss(x, zero, 1, "sum"), [1, -1, 0])).toEqual([1, -1, 0]);
    expect(grad((x) => nn.smoothL1Loss(x, zero, 1, "sum"), [1, -1, 0])).toEqual([1, -1, 0]);
  });
});
