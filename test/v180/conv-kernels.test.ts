import { describe, expect, it } from "vitest";
import {
  concatGrad,
  GradTensor,
  im2colGrad,
  noGrad,
  randn,
  type Tensor,
  tensor,
} from "../../src/ndarray";
import { Conv1d, Conv2d, MaxPool2d } from "../../src/nn";
import { setSeed } from "../../src/random";

const bits = (t: Tensor | null) => {
  if (t === null) return null;
  const values = Float64Array.from(t.flatten().toArray() as number[]);
  return [t.dtype, [...t.shape], [...new BigUint64Array(values.buffer)].map(String)];
};

type Spec = {
  readonly batch: number;
  readonly channels: [number, number];
  readonly image: [number, number];
  readonly kernel: [number, number];
  readonly stride?: [number, number];
  readonly padding?: [number, number];
  readonly groups?: number;
  readonly bias?: boolean;
};

/** The same convolution from separate graph nodes. */
function composed(x: GradTensor, conv: Conv2d, s: Spec): GradTensor {
  const groups = s.groups ?? 1;
  const [inC, outC] = [s.channels[0] / groups, s.channels[1] / groups];
  const flat = conv.weight.reshape([s.channels[1], inC * s.kernel[0] * s.kernel[1]]);
  const parts: GradTensor[] = [];
  for (let g = 0; g < groups; g++) {
    const part = groups === 1 ? x : x.slice({}, { start: g * inC, end: (g + 1) * inC });
    const w = groups === 1 ? flat : flat.slice({ start: g * outC, end: (g + 1) * outC });
    const cols = im2colGrad(part, s.kernel, s.stride ?? [1, 1], s.padding ?? [0, 0]);
    parts.push(cols.matmul(w.transpose()));
  }
  const size = (i: 0 | 1) =>
    Math.floor((s.image[i] + 2 * (s.padding?.[i] ?? 0) - s.kernel[i]) / (s.stride?.[i] ?? 1)) + 1;
  const shape = [s.batch, outC, size(0), size(1)];
  const images = parts.map((p) => p.transpose([0, 2, 1]).reshape(shape));
  const joined = images.reduce((a, b) => concatGrad([a, b], 1));
  return conv.bias ? joined.add(conv.bias.reshape([1, s.channels[1], 1, 1])) : joined;
}

const SPECS: Record<string, Spec> = {
  "one product below the limit": { batch: 1, channels: [1, 2], image: [4, 4], kernel: [2, 2] },
  "many images below the limit": { batch: 9, channels: [2, 3], image: [4, 5], kernel: [3, 2] },
  "groups of images": {
    batch: 11,
    channels: [3, 8],
    image: [9, 8],
    kernel: [3, 3],
    padding: [1, 1],
  },
  "one image per group": {
    batch: 3,
    channels: [8, 16],
    image: [16, 15],
    kernel: [3, 3],
    stride: [2, 1],
    padding: [2, 0],
  },
  "no bias": {
    batch: 2,
    channels: [4, 5],
    image: [7, 7],
    kernel: [5, 1],
    padding: [0, 3],
    bias: false,
  },
  "channel groups": {
    batch: 5,
    channels: [6, 9],
    image: [8, 6],
    kernel: [3, 3],
    padding: [1, 1],
    groups: 3,
  },
  depthwise: { batch: 1, channels: [4, 4], image: [12, 12], kernel: [3, 3], groups: 4 },
  "one output channel": { batch: 4, channels: [3, 1], image: [10, 10], kernel: [1, 1] },
  "one output position": { batch: 6, channels: [2, 7], image: [3, 4], kernel: [3, 4] },
  "a padding wider than the kernel": {
    batch: 2,
    channels: [1, 2],
    image: [2, 3],
    kernel: [2, 2],
    padding: [3, 4],
  },
};

describe("fused convolution", () => {
  for (const [name, s] of Object.entries(SPECS)) {
    for (const dtype of ["float32", "float64"] as const) {
      it(`equals the separate operations bit for bit: ${name}, ${dtype}`, () => {
        setSeed(7);
        const make = () => {
          setSeed(8);
          return new Conv2d(s.channels[0], s.channels[1], s.kernel, {
            stride: s.stride ?? 1,
            padding: s.padding ?? 0,
            groups: s.groups ?? 1,
            bias: s.bias ?? true,
            dtype,
          });
        };
        const data = randn([s.batch, s.channels[0], ...s.image], { dtype });
        const run = (forward: (x: GradTensor, conv: Conv2d) => GradTensor) => {
          const conv = make();
          const x = GradTensor.fromTensor(data.clone(), { requiresGrad: true });
          const y = forward(x, conv);
          const once = y.mul(y).sum();
          once.backward();
          const first = [x.grad, conv.weight.grad, conv.bias?.grad ?? null].map(bits);
          once.backward();
          return [bits(y.tensor), first, bits(x.grad), bits(conv.weight.grad)];
        };
        expect(run((x, conv) => conv.forward(x))).toEqual(run((x, conv) => composed(x, conv, s)));
      });
    }
  }

  it("reads the input of the forward pass after the input has changed", () => {
    const conv = new Conv2d(1, 2, 3);
    const data = randn([2, 1, 5, 5]);
    const grads = [false, true].map((change) => {
      conv.zeroGrad();
      const x = data.clone();
      const y = conv.forward(GradTensor.fromTensor(x)).sum();
      if (change) (x.data as Float32Array).fill(99);
      y.backward();
      return bits(conv.weight.grad);
    });
    expect(grads[1]).toEqual(grads[0]);
  });

  it("takes strided inputs and gives the same values without a graph", () => {
    const conv = new Conv2d(2, 3, 3, { padding: 1 });
    const x = randn([4, 6, 5, 2]).transpose([0, 3, 1, 2]);
    const dense = conv.forward(GradTensor.fromTensor(x.clone())).tensor;
    expect(bits(conv.forward(GradTensor.fromTensor(x)).tensor)).toEqual(bits(dense));
    noGrad(() => expect(bits(conv.forward(x) as Tensor)).toEqual(bits(dense)));
  });

  it("only fills the gradients that are asked for", () => {
    const conv = new Conv1d(2, 3, 2);
    conv.freezeParameters(["weight"]);
    const x = GradTensor.fromTensor(randn([2, 2, 6]), { requiresGrad: true });
    conv.forward(x).sum().backward();
    expect(conv.weight.grad).toBeNull();
    expect(x.grad?.shape).toEqual([2, 2, 6]);
    expect(conv.bias?.grad?.toArray()).toEqual([10, 10, 10]);
  });
});

describe("pooling gradients", () => {
  it("adds up overlapping windows in float64 and returns float32", () => {
    const x = GradTensor.fromTensor(tensor([[[[1, 5, 2, 4]]]], { dtype: "float32" }), {
      requiresGrad: true,
    });
    const pool = new MaxPool2d([1, 2], { stride: [1, 1] });
    const weights = tensor([[[[0.1, 0.2, 0.3]]]], { dtype: "float32" });
    pool.forward(x).mul(weights).sum().backward();
    const [a, b, c] = Float32Array.of(0.1, 0.2, 0.3) as unknown as [number, number, number];
    expect(x.grad?.dtype).toBe("float32");
    expect(x.grad?.toArray()).toEqual([[[[0, Math.fround(a + b), 0, c]]]]);
  });
});
