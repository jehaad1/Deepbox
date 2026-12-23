import { describe, expect, it } from "vitest";
import { customOp, GradTensor, noGrad, type Tensor, tensor } from "../../src/ndarray";
import * as nn from "../../src/nn";
import { Adam } from "../../src/optim";
import { randn, setSeed } from "../../src/random";
import { leaf } from "./_gradcheck";

/** A copy of the numbers of a tensor. */
const copy = (t: Tensor | null | undefined): number[] => [
  ...((t as Tensor).flatten().toArray() as number[]),
];

const gradOf = (x: GradTensor): Tensor => x.grad as Tensor;

/**
 * Backward passes add contributions in place when the buffer belongs to one node alone.
 * No tensor that a caller can hold may change because of that.
 */
describe("gradient buffers that callers can hold never change", () => {
  it("keeps gradients of earlier passes", () => {
    const x = leaf([4, 3], 1);
    const loss = x.mul(x).add(x.exp()).add(x.tanh()).sum();
    loss.backward();
    const first = gradOf(x);
    const values = copy(first);
    loss.backward();
    const second = gradOf(x);
    expect(second).not.toBe(first);
    expect(copy(first)).toEqual(values);
    const sums = copy(second);
    sums.forEach((v, i) => {
      expect(v).toBeCloseTo(2 * (values[i] as number), 12);
    });
    loss.backward();
    expect(copy(second)).toEqual(sums);
    expect(copy(first)).toEqual(values);
  });

  it("keeps gradients and values of intermediate nodes when the graph is used again", () => {
    const x = leaf([3, 3], 2);
    const nodes: GradTensor[] = [];
    const keep = (t: GradTensor): GradTensor => {
      nodes.push(t);
      return t;
    };
    const a = keep(x.matmul(x.transpose()));
    const b = keep(keep(a.tanh()).add(keep(a.sigmoid())));
    const c = keep(keep(b.reshape([9])).slice({ start: 2 }));
    const d = keep(c.add(keep(b.flatten()).slice({ end: 7 })));
    const loss = keep(keep(d.mul(d)).sum()).add(keep(b.mean(0)).sum());
    loss.backward();
    const held = nodes.map((n) => gradOf(n));
    const grads = held.map(copy);
    const values = nodes.map((n) => copy(n.tensor));
    const leafGrad = copy(x.grad);
    x.zeroGrad();
    loss.backward();
    expect(held.map(copy)).toEqual(grads);
    expect(nodes.map((n) => copy(n.grad))).toEqual(grads);
    expect(nodes.map((n) => copy(n.tensor))).toEqual(values);
    expect(copy(x.grad)).toEqual(leafGrad);
  });

  it("keeps the seed gradient and a gradient passed to setGrad", () => {
    const x = leaf([3], 3);
    const y = x.mul(2);
    const seed = tensor([1, 2, 3], { dtype: "float64" });
    y.add(y).add(x).backward(seed);
    y.backward(seed);
    x.backward(seed);
    x.backward(seed);
    expect(copy(seed)).toEqual([1, 2, 3]);
    const own = tensor([5, 5, 5], { dtype: "float64" });
    x.setGrad(own);
    x.mul(3).sum().backward();
    x.mul(3).sum().backward();
    expect(copy(own)).toEqual([5, 5, 5]);
    expect(copy(x.grad)).toEqual([11, 11, 11]);
  });

  it("keeps tensors returned by the backward function of a custom operation", () => {
    const x = leaf([3], 4);
    const y = leaf([3], 5);
    const mine = tensor([1, 2, 3], { dtype: "float64" });
    const seen: Tensor[] = [];
    const op = (): GradTensor =>
      customOp(tensor([0, 0, 0], { dtype: "float64" }), [
        [x, () => mine],
        [
          y,
          (g) => {
            seen.push(g);
            return mine;
          },
        ],
      ]);
    const inner = x.mul(1);
    const both = op()
      .add(op())
      .add(inner)
      .add(
        customOp(tensor([0, 0, 0], { dtype: "float64" }), [
          [inner, () => mine],
          [inner, () => mine],
        ])
      );
    both.sum().backward();
    both.sum().backward();
    expect(copy(mine)).toEqual([1, 2, 3]);
    expect(copy(y.grad)).toEqual([4, 8, 12]);
    expect(copy(x.grad)).toEqual([10, 18, 26]);
    for (const g of seen) expect(copy(g)).toEqual([1, 1, 1]);
  });

  it("keeps a gradient that is read in the middle of a backward pass", () => {
    const x = leaf([2], 6);
    const read: Array<{ tensor: Tensor; values: number[] }> = [];
    const spy = customOp(tensor([0, 0], { dtype: "float64" }), [
      [
        x,
        (g) => {
          if (x.grad !== null) read.push({ tensor: x.grad, values: copy(x.grad) });
          return g;
        },
      ],
    ]);
    x.mul(2).add(x.mul(3)).add(spy).add(spy.mul(1)).add(x.exp()).add(x.mul(5)).sum().backward();
    x.mul(2).add(spy).sum().backward();
    expect(read.length).toBeGreaterThan(0);
    for (const { tensor: t, values } of read) expect(copy(t)).toEqual(values);
  });

  it("gives every leaf its own buffer and its own shape", () => {
    const x = leaf([2, 2], 7);
    const y = leaf([2, 2], 8);
    x.add(y).add(x.sub(y)).mul(1).sum().backward();
    x.mul(y).sum().backward();
    const [gx, gy] = [gradOf(x), gradOf(y)];
    expect(gx.data).not.toBe(gy.data);
    expect(gx.shape).not.toBe(x.shape);
    for (const p of [x, y]) {
      expect(gradOf(p).data).not.toBe(x.tensor.data);
      expect(gradOf(p).data).not.toBe(y.tensor.data);
    }
    const before = copy(gy);
    (gx.data as Float64Array).fill(0);
    expect(copy(gy)).toEqual(before);
  });

  it("keeps outputs, gradients and aliases of parameters during training", () => {
    setSeed(1);
    const model = new nn.Sequential(new nn.Linear(6, 5), new nn.ReLU(), new nn.Linear(5, 2));
    const alias = [...model.parameters()][0] as GradTensor;
    const input = GradTensor.fromTensor(randn([4, 6], { dtype: "float32" }), {
      requiresGrad: true,
    });
    const optimizer = new Adam(model.parameters(), { lr: 0.01 });
    const held: Array<{ tensor: Tensor; values: number[] }> = [];
    const hold = (t: Tensor | null): void => {
      held.push({ tensor: t as Tensor, values: copy(t) });
    };
    for (let i = 0; i < 4; i++) {
      optimizer.zeroGrad();
      const tied = alias.matmul(alias.transpose()).sum();
      const out = model.forward(input) as GradTensor;
      const loss = out.square().mean().add(tied.mul(0.1));
      loss.backward();
      hold(out.tensor);
      hold(out.grad);
      hold(loss.tensor);
      hold(input.grad);
      for (const p of model.parameters()) hold(p.grad);
      const weights = [...model.parameters()].map((p) => copy(p.tensor));
      noGrad(() => model.forward(input));
      loss.backward();
      expect([...model.parameters()].map((p) => copy(p.tensor))).toEqual(weights);
      optimizer.step();
    }
    for (const { tensor: t, values } of held) expect(copy(t)).toEqual(values);
  });
});
