import { describe, expect, it } from "vitest";
import {
  GradTensor,
  mul,
  noGrad,
  randn,
  type Tensor,
  tensor,
  varianceGrad,
} from "../../src/ndarray";
import { GroupNorm, LayerNorm, MultiheadAttention, mseLoss, rmseLoss } from "../../src/nn";
import { fusedProjection } from "../../src/nn/layers/_fused";

const bits = (t: Tensor | null) => {
  if (t === null) return null;
  const values = Float64Array.from(t.flatten().toArray() as number[]);
  return [t.dtype, [...t.shape], [...new BigUint64Array(values.buffer)].map(String)];
};

const leaf = (t: Tensor) => GradTensor.fromTensor(t.clone(), { requiresGrad: true });

/** Output, and the gradients after one and two backward passes with uneven weights. */
function run(forward: (...leaves: GradTensor[]) => GradTensor, ...inputs: Tensor[]) {
  const leaves = inputs.map(leaf);
  const y = forward(...leaves);
  const loss = y.mul(y).sum();
  loss.backward();
  const once = leaves.map((t) => bits(t.grad));
  loss.backward();
  return [bits(y.tensor), once, leaves.map((t) => bits(t.grad))];
}

describe("fused projection", () => {
  for (const [batch, rows, k, n] of [
    [1, 1, 3, 2],
    [2, 3, 4, 5],
    [8, 2, 9, 7],
    [1, 40, 8, 8],
    [3, 40, 32, 32],
    [5, 6, 32, 1],
    [4, 7, 1, 40],
  ] as const) {
    for (const dtype of ["float32", "float64"] as const) {
      it(`equals matmul and add bit for bit: ${[batch, rows, k, n]} ${dtype}`, () => {
        const inputs = [randn([batch, rows, k], { dtype }), randn([n, k], { dtype })];
        const b = randn([n], { dtype });
        const missing = () => {
          throw new Error("the fused kernel did not run");
        };
        type G = GradTensor;
        const fused = (x: G, w: G, c?: G) => fusedProjection(x, w, c) ?? missing();
        const chain = (x: G, w: G, c?: G) => {
          const y = x.matmul(w.transpose());
          return c ? y.add(c) : y;
        };
        expect(run(fused as never, ...inputs, b)).toEqual(run(chain as never, ...inputs, b));
        expect(run(fused as never, ...inputs)).toEqual(run(chain as never, ...inputs));
      });
    }
  }

  it("leaves strided operands to the general path", () => {
    const x = randn([4, 3, 2]).transpose([2, 1, 0]);
    expect(fusedProjection(leaf(randn([2, 3, 4])), leaf(randn([5, 4])), undefined)).not.toBeNull();
    const strided = GradTensor.fromTensor(x);
    expect(fusedProjection(strided, leaf(randn([5, 4])), undefined)).toBeNull();
    const mha = new MultiheadAttention(4, 2);
    const same = mha.forward(GradTensor.fromTensor(x.clone())).tensor.toArray() as number[][][];
    const got = mha.forward(strided).tensor.toArray() as number[][][];
    for (const [i, v] of got.flat(2).entries()) {
      expect(v).toBeCloseTo(same.flat(2)[i] as number, 5);
    }
  });
});

/** Layer normalization from separate graph nodes. */
function normChain(input: GradTensor, eps: number, gamma?: GradTensor, beta?: GradTensor) {
  // Collects the four gradient terms, so that a second pass adds their sum to the leaf.
  const x = input.reshape(input.shape);
  const mean = x.mean(-1, true);
  const variance = varianceGrad(x, -1, 0).reshape(mean.shape);
  const root = variance.add(GradTensor.scalar(eps, { dtype: "float32" })).sqrt();
  let y = x.sub(mean).div(root);
  if (gamma) y = y.mul(gamma);
  return beta ? y.add(beta) : y;
}

describe("fused normalization", () => {
  for (const shape of [[7], [1, 5], [4, 2], [6, 33], [3, 5, 8], [1, 4, 16], [2, 1, 3, 9]]) {
    for (const affine of [true, false]) {
      it(`LayerNorm equals the chain bit for bit: [${shape}], affine ${affine}`, () => {
        const n = shape[shape.length - 1] as number;
        const x = mul(randn(shape), tensor(3));
        const params = affine ? [randn([n]), randn([n])] : [];
        const layer = (input: GradTensor, gamma?: GradTensor, beta?: GradTensor) => {
          const ln = new LayerNorm(n, { elementwiseAffine: affine });
          // The leaves of the comparison take the place of the parameters.
          Object.assign(ln, { gamma, beta });
          return ln.forward(input);
        };
        const chain = (input: GradTensor, gamma?: GradTensor, beta?: GradTensor) =>
          normChain(input, 1e-5, gamma, beta);
        expect(run(layer, x, ...params)).toEqual(run(chain, x, ...params));
      });
    }
  }

  it("GroupNorm equals the chain bit for bit", () => {
    const x = randn([3, 6, 4, 5]);
    const chain = (input: GradTensor) =>
      normChain(input.reshape([3, 2, 60]), 1e-5).reshape([3, 6, 4, 5]);
    expect(run((i) => new GroupNorm(2, 6, { affine: false }).forward(i), x)).toEqual(run(chain, x));
  });

  it("gives NaN for a row with an infinity and leaves the other rows alone", () => {
    const x = tensor([
      [1, Number.POSITIVE_INFINITY, 2],
      [1, 2, 3],
    ]);
    const y = noGrad(() => new LayerNorm(3).forward(x) as Tensor).toArray() as number[][];
    expect(y[0]).toEqual([Number.NaN, Number.NaN, Number.NaN]);
    expect(y[1]?.[1]).toBe(0);
  });

  it("does not depend on changes of the input after the forward pass", () => {
    const grads = [false, true].map((change) => {
      const ln = new LayerNorm(4);
      const x = tensor([[1, 5, 2, 8]], { dtype: "float32" });
      const input = GradTensor.fromTensor(x, { requiresGrad: true });
      const y = ln.forward(input);
      if (change) (x.data as Float32Array).fill(0);
      y.mul(tensor([[1, 2, 3, 4]], { dtype: "float32" }))
        .sum()
        .backward();
      return [input.grad, ln.parameters().next().value?.grad ?? null].map(bits);
    });
    expect(grads[1]).toEqual(grads[0]);
  });
});

describe("fused squared error", () => {
  for (const dtype of ["float32", "float64"] as const) {
    for (const shape of [[1], [3, 4], [600]]) {
      it(`equals the chain bit for bit: [${shape}] ${dtype}`, () => {
        const data = [randn(shape, { dtype }), randn(shape, { dtype })];
        const squares = (a: GradTensor, b: GradTensor) => {
          const d = a.sub(b);
          return d.mul(d);
        };
        type Pair = [GradTensor, GradTensor];
        const of = (f: (...p: Pair) => GradTensor) => run(f as never, ...data);
        expect(of((a, b) => mseLoss(a, b))).toEqual(of((a, b) => squares(a, b).mean()));
        expect(of((a, b) => mseLoss(a, b, "sum"))).toEqual(of((a, b) => squares(a, b).sum()));
        expect(of((a, b) => rmseLoss(a, b))).toEqual(of((a, b) => squares(a, b).mean().sqrt()));
      });
    }
  }

  it("adds both gradients when the operands are one tensor", () => {
    const x = leaf(tensor([1, 2, 3]));
    mseLoss(x, x).backward();
    expect(x.grad?.toArray()).toEqual([0, 0, 0]);
  });
});
