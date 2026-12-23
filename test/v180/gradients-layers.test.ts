import { describe, expect, it } from "vitest";
import { GradTensor, Tensor, tensor } from "../../src/ndarray";
import * as nn from "../../src/nn";
import { setSeed } from "../../src/random";
import { gradcheck, leaf } from "./_gradcheck";

const f64 = { dtype: "float64" } as const;
type Layer = nn.Module;
type Case = readonly [
  name: string,
  make: (options: { readonly dtype: "float32" | "float64" }) => Layer,
  shape: readonly number[],
];

/** The first output of a layer as a graph node. Embeddings return a plain tensor in `noGrad`. */
function firstOutput(out: unknown): GradTensor {
  const first: unknown = Array.isArray(out) ? out[0] : out;
  return first instanceof Tensor ? GradTensor.fromTensor(first) : (first as GradTensor);
}

/** Check the gradients of the input and of every parameter. The seed fixes random masks. */
function check(layer: Layer, shape: readonly number[], options?: { tolerance?: number }): void {
  const x = leaf(shape, 3);
  gradcheck(
    () => {
      setSeed(11);
      return firstOutput(layer.forward(x));
    },
    [x, ...layer.parameters()],
    options
  );
}

const ACTIVATIONS: readonly Case[] = (
  [
    ["ReLU", () => new nn.ReLU()],
    ["Sigmoid", () => new nn.Sigmoid()],
    ["Tanh", () => new nn.Tanh()],
    ["LeakyReLU", () => new nn.LeakyReLU(0.1)],
    ["ELU", () => new nn.ELU(1.2)],
    ["GELU", () => new nn.GELU()],
    ["GELU erf", () => new nn.GELU("none")],
    ["Hardtanh", () => new nn.Hardtanh(-0.7, 0.8)],
    ["Tanhshrink", () => new nn.Tanhshrink()],
    ["Softmin", () => new nn.Softmin()],
    ["Softmax", () => new nn.Softmax(1)],
    ["LogSoftmax", () => new nn.LogSoftmax()],
    ["Softplus", () => new nn.Softplus(2)],
    ["Swish", () => new nn.Swish()],
    ["Mish", () => new nn.Mish()],
    ["SiLU", () => new nn.SiLU()],
    ["SELU", () => new nn.SELU()],
    ["Hardsigmoid", () => new nn.Hardsigmoid()],
    ["Hardswish", () => new nn.Hardswish()],
    ["PReLU", (f64) => new nn.PReLU(1, 0.25, f64)],
    ["PReLU per channel", (f64) => new nn.PReLU(4, 0.25, f64)],
    ["GLU", () => new nn.GLU(1)],
    ["Softsign", () => new nn.Softsign()],
    ["ReLU6", () => new nn.ReLU6()],
    ["LogSigmoid", () => new nn.LogSigmoid()],
    ["CELU", () => new nn.CELU(1.5)],
    ["Softshrink", () => new nn.Softshrink(0.4)],
    ["Hardshrink", () => new nn.Hardshrink(0.4)],
    ["Threshold", () => new nn.Threshold(0.2, -1)],
  ] satisfies ReadonlyArray<readonly [string, Case[1]]>
).map(([name, make]) => [name, make, [2, 4, 3]]);

const LAYERS: readonly Case[] = [
  ["Softmax2d", () => new nn.Softmax2d(), [2, 3, 2, 2]],
  ["Linear", (f64) => new nn.Linear(4, 3, f64), [5, 4]],
  ["Linear without bias", (f64) => new nn.Linear(4, 3, { ...f64, bias: false }), [2, 3, 4]],
  ["Linear vector", (f64) => new nn.Linear(4, 3, f64), [4]],
  ["Linear wide", (f64) => new nn.Linear(16, 12, f64), [8, 16]],
  ["Identity", () => new nn.Identity(), [2, 3]],
  ["Flatten", () => new nn.Flatten(), [2, 3, 2]],
  ["Unflatten", () => new nn.Unflatten(1, [2, 3]), [2, 6]],
  ["Dropout", () => new nn.Dropout(0.4), [4, 5]],
  ["Dropout2d", () => new nn.Dropout2d(0.4), [2, 4, 2, 2]],
  ["AlphaDropout", () => new nn.AlphaDropout(0.3), [4, 5]],
  ["Conv1d", (f64) => new nn.Conv1d(2, 3, 3, { ...f64, stride: 2, padding: 1 }), [2, 2, 6]],
  ["Conv1d groups", (f64) => new nn.Conv1d(4, 4, 2, { ...f64, groups: 2, dilation: 2 }), [1, 4, 6]],
  ["Conv2d", (f64) => new nn.Conv2d(2, 3, 3, { ...f64, padding: 1 }), [2, 2, 4, 5]],
  [
    "Conv2d stride, dilation and groups",
    (f64) => new nn.Conv2d(4, 2, [2, 3], { ...f64, stride: [2, 1], dilation: [1, 2], groups: 2 }),
    [1, 4, 5, 6],
  ],
  [
    "Conv2d depthwise",
    (f64) => new nn.Conv2d(3, 6, 3, { ...f64, groups: 3, bias: false }),
    [1, 3, 4, 4],
  ],
  ["Conv2d 1x1", (f64) => new nn.Conv2d(3, 2, 1, f64), [2, 3, 3, 3]],
  ["Conv2d same", (f64) => new nn.Conv2d(2, 2, 3, { ...f64, padding: "same" }), [1, 2, 4, 4]],
  ...(["reflect", "replicate", "circular"] as const).map(
    (paddingMode): Case => [
      `Conv2d ${paddingMode}`,
      (f64) => new nn.Conv2d(1, 2, 3, { ...f64, padding: 1, paddingMode }),
      [1, 1, 4, 4],
    ]
  ),
  ["Conv3d", (f64) => new nn.Conv3d(2, 2, 2, { ...f64, padding: 1, stride: 2 }), [1, 2, 3, 3, 3]],
  ["Conv3d groups", (f64) => new nn.Conv3d(2, 4, 2, { ...f64, groups: 2 }), [1, 2, 3, 3, 3]],
  [
    "ConvTranspose1d",
    (f64) => new nn.ConvTranspose1d(2, 3, 3, { ...f64, stride: 2, padding: 1, outputPadding: 1 }),
    [2, 2, 4],
  ],
  [
    "ConvTranspose2d",
    (f64) => new nn.ConvTranspose2d(2, 3, 3, { ...f64, stride: 2, padding: 1, outputPadding: 1 }),
    [1, 2, 3, 3],
  ],
  [
    "ConvTranspose2d groups",
    (f64) => new nn.ConvTranspose2d(2, 4, 2, { ...f64, groups: 2 }),
    [1, 2, 3, 3],
  ],
  ["MaxPool1d", () => new nn.MaxPool1d(3, { stride: 2, padding: 1 }), [2, 2, 7]],
  ["MaxPool2d", () => new nn.MaxPool2d(2), [2, 2, 4, 4]],
  [
    "MaxPool2d overlap",
    () => new nn.MaxPool2d(3, { stride: 2, padding: 1, ceilMode: true }),
    [1, 2, 6, 5],
  ],
  ["MaxPool3d", () => new nn.MaxPool3d(2), [1, 2, 4, 4, 2]],
  ["AvgPool1d", () => new nn.AvgPool1d(3, { stride: 2, padding: 1 }), [2, 2, 7]],
  ["AvgPool2d", () => new nn.AvgPool2d(2), [2, 2, 4, 4]],
  [
    "AvgPool2d without padding in the count",
    () => new nn.AvgPool2d(3, { stride: 2, padding: 1, countIncludePad: false, ceilMode: true }),
    [1, 2, 6, 5],
  ],
  ["AvgPool3d", () => new nn.AvgPool3d(2, { padding: 1 }), [1, 1, 4, 4, 2]],
  ["AdaptiveAvgPool1d", () => new nn.AdaptiveAvgPool1d(3), [2, 2, 7]],
  ["AdaptiveAvgPool2d", () => new nn.AdaptiveAvgPool2d([2, 3]), [1, 2, 5, 4]],
  ["AdaptiveMaxPool1d", () => new nn.AdaptiveMaxPool1d(3), [2, 2, 7]],
  ["AdaptiveMaxPool2d", () => new nn.AdaptiveMaxPool2d([2, 3]), [1, 2, 5, 4]],
  ["BatchNorm1d", (f64) => new nn.BatchNorm1d(3, f64), [5, 3]],
  ["BatchNorm1d sequences", (f64) => new nn.BatchNorm1d(3, f64), [3, 3, 4]],
  ["BatchNorm2d", (f64) => new nn.BatchNorm2d(2, f64), [3, 2, 2, 3]],
  [
    "BatchNorm2d without scale",
    (f64) => new nn.BatchNorm2d(2, { ...f64, affine: false }),
    [3, 2, 2, 3],
  ],
  ["BatchNorm3d", (f64) => new nn.BatchNorm3d(2, f64), [2, 2, 2, 2, 2]],
  ["LayerNorm", (f64) => new nn.LayerNorm(4, f64), [3, 4]],
  ["LayerNorm of two axes", (f64) => new nn.LayerNorm([3, 4], f64), [2, 3, 4]],
  [
    "LayerNorm without scale",
    (f64) => new nn.LayerNorm(4, { ...f64, elementwiseAffine: false }),
    [3, 4],
  ],
  ["RMSNorm", (f64) => new nn.RMSNorm(4, f64), [2, 3, 4]],
  ["GroupNorm", (f64) => new nn.GroupNorm(2, 4, f64), [2, 4, 3]],
  ["InstanceNorm", (f64) => new nn.InstanceNorm(2, { ...f64, affine: true }), [2, 2, 3, 3]],
  ["InstanceNorm1d", (f64) => new nn.InstanceNorm1d(2, f64), [2, 2, 4]],
  ["InstanceNorm2d", (f64) => new nn.InstanceNorm2d(2, { ...f64, affine: true }), [2, 2, 3, 3]],
  ["InstanceNorm3d", (f64) => new nn.InstanceNorm3d(2, f64), [1, 2, 2, 2, 3]],
  ["LocalResponseNorm", () => new nn.LocalResponseNorm(3, { alpha: 0.5 }), [2, 4, 3]],
  ["ZeroPad2d", () => new nn.ZeroPad2d([1, 2, 0, 1]), [1, 2, 3, 3]],
  ["ConstantPad2d", () => new nn.ConstantPad2d(1, 0.5), [1, 2, 3, 3]],
  ["ReflectionPad2d", () => new nn.ReflectionPad2d([2, 1, 1, 2]), [1, 2, 3, 4]],
  ["ReplicationPad2d", () => new nn.ReplicationPad2d([2, 1, 1, 2]), [1, 2, 3, 4]],
  ["Upsample nearest", () => new nn.Upsample({ scaleFactor: 2 }), [1, 2, 3, 2]],
  ["Upsample bilinear", () => new nn.Upsample({ size: [5, 4], mode: "bilinear" }), [1, 2, 3, 3]],
  [
    "Upsample bilinear with aligned corners",
    () => new nn.Upsample({ scaleFactor: [2, 3], mode: "bilinear", alignCorners: true }),
    [1, 1, 3, 2],
  ],
  ["RNN", (f64) => new nn.RNN(3, 4, f64), [2, 4, 3]],
  [
    "RNN relu, two layers, both directions",
    (f64) => new nn.RNN(3, 2, { ...f64, nonlinearity: "relu", numLayers: 2, bidirectional: true }),
    [2, 3, 3],
  ],
  ["LSTM", (f64) => new nn.LSTM(3, 4, f64), [2, 4, 3]],
  [
    "LSTM two layers, both directions",
    (f64) => new nn.LSTM(3, 4, { ...f64, numLayers: 2, bidirectional: true }),
    [2, 3, 3],
  ],
  ["GRU", (f64) => new nn.GRU(3, 4, f64), [2, 4, 3]],
  [
    "GRU without bias, sequence first, two layers with dropout",
    (f64) =>
      new nn.GRU(3, 3, { ...f64, bias: false, batchFirst: false, numLayers: 2, dropout: 0.3 }),
    [3, 2, 3],
  ],
  ["PositionalEncoding", () => new nn.PositionalEncoding(4, { dropout: 0 }), [2, 3, 4]],
  [
    "Sequential",
    (f64) => new nn.Sequential(new nn.Linear(3, 4, f64), new nn.Tanh(), new nn.Linear(4, 2, f64)),
    [3, 3],
  ],
];

/** Gradients of the input and the parameters in float32 and in float64 from the same values. */
function compareWithFloat32(make: Case[1], shape: readonly number[]): void {
  const layer64 = make(f64);
  const layer32 = make({ dtype: "float32" });
  const x64 = leaf(shape, 3);
  const x32 = GradTensor.fromTensor(x64.tensor.astype("float32"), { requiresGrad: true });
  const from = [...layer64.parameters()];
  const to = [...layer32.parameters()];
  to.forEach((p, i) => {
    const source = (from[i] as GradTensor).tensor;
    (p.tensor.data as Float32Array).set(source.data as Float64Array, p.tensor.offset);
  });
  const run = (layer: Layer, x: GradTensor): void => {
    setSeed(11);
    const out = firstOutput(layer.forward(x));
    out.mul(out).sum().backward();
  };
  run(layer64, x64);
  run(layer32, x32);
  [x32, ...to].forEach((p, i) => {
    const expected = ([x64, ...from][i] as GradTensor).grad as Tensor;
    expect(p.grad?.dtype).toBe("float32");
    const got = (p.grad as Tensor).flatten().toArray() as number[];
    const want = expected.flatten().toArray() as number[];
    const scale = Math.max(1, ...want.map(Math.abs));
    got.forEach((g, k) => {
      expect(Math.abs(g - (want[k] as number)) / scale).toBeLessThan(2e-6);
    });
  });
}

describe("gradients of layers against central differences", () => {
  for (const [name, make, shape] of [...ACTIVATIONS, ...LAYERS]) {
    it(name, () => {
      setSeed(5);
      check(make(f64), shape);
      compareWithFloat32(make, shape);
    });
  }

  it("BatchNorm in evaluation mode uses the stored statistics", () => {
    setSeed(5);
    const layer = new nn.BatchNorm1d(3, f64);
    layer.forward(leaf([6, 3], 9));
    layer.eval();
    check(layer, [2, 3]);
  });

  it("SpectralNorm with fixed singular vectors", () => {
    setSeed(5);
    const layer = new nn.SpectralNorm(new nn.Linear(4, 3, f64), "weight", 40);
    layer.forward(leaf([2, 4], 9));
    layer.eval();
    check(layer, [2, 4]);
  });

  it("initial and final states of recurrent layers", () => {
    setSeed(5);
    const options = { ...f64, numLayers: 2 } as const;
    const x = leaf([2, 3, 3], 1);
    const h = leaf([2, 2, 2], 2);
    const c = leaf([2, 2, 2], 3);
    for (const layer of [new nn.RNN(3, 2, options), new nn.GRU(3, 2, options)]) {
      for (const part of [0, 1] as const) {
        gradcheck(() => layer.forwardWithState(x, h)[part] as GradTensor, [x, h]);
      }
    }
    const lstm = new nn.LSTM(3, 2, options);
    const run = (): unknown[] => lstm.forwardWithState(x, h, c).flat();
    for (const part of [0, 1, 2]) gradcheck(() => run()[part] as GradTensor, [x, h, c]);
  });

  it("Embedding and EmbeddingBag", () => {
    setSeed(5);
    const ids = tensor(
      [
        [1, 0, 3],
        [3, 3, 2],
      ],
      { dtype: "int32" }
    );
    const embedding = new nn.Embedding(5, 3, f64);
    gradcheck(() => firstOutput(embedding.forward(ids)), [embedding.weight]);
    for (const mode of ["sum", "mean", "max"] as const) {
      const bag = new nn.EmbeddingBag(5, 3, { ...f64, mode });
      gradcheck(() => firstOutput(bag.forward(ids)), [bag.weight]);
    }
    const padded = new nn.Embedding(5, 2, { ...f64, paddingIdx: 3 });
    firstOutput(padded.forward(ids)).sum().backward();
    expect((padded.weight.grad as Tensor).toArray()).toEqual([
      [1, 1],
      [1, 1],
      [1, 1],
      [0, 0],
      [0, 0],
    ]);
  });

  it("MultiheadAttention: query, key and value, with and without masks", () => {
    setSeed(5);
    const layer = new nn.MultiheadAttention(4, 2, f64);
    const q = leaf([2, 3, 4], 1);
    const k = leaf([2, 5, 4], 2);
    const v = leaf([2, 5, 4], 3);
    gradcheck(() => firstOutput(layer.forward(q, k, v)), [q, k, v, ...layer.parameters()]);
    gradcheck(() => firstOutput(layer.forward(q, q, q)), [q]);
    gradcheck(() => firstOutput(layer.forward(q, q, q, nn.causalMask(3))), [q]);
  });

  it.each([true, false])("transformer layers with normFirst %s", (normFirst) => {
    setSeed(5);
    const options = { ...f64, dropout: 0, normFirst, activation: "gelu" } as const;
    const encoder = new nn.TransformerEncoderLayer(4, 2, 6, options);
    check(encoder, [2, 3, 4]);
    const decoder = new nn.TransformerDecoderLayer(4, 2, 6, options);
    const x = leaf([1, 3, 4], 1);
    const memory = leaf([1, 2, 4], 2);
    gradcheck(() => firstOutput(decoder.forward(x, memory)), [x, memory, ...decoder.parameters()]);
  });

  it("stacked transformers", () => {
    setSeed(5);
    const options = { ...f64, dropout: 0 } as const;
    const encoder = new nn.TransformerEncoder(
      new nn.TransformerEncoderLayer(4, 2, 5, { ...options, activation: "gelu" }),
      2
    );
    check(encoder, [1, 3, 4]);
    const decoder = new nn.TransformerDecoder(
      new nn.TransformerDecoderLayer(4, 2, 5, { ...options, activation: "gelu" }),
      2
    );
    const memory = leaf([1, 2, 4], 6);
    const y = leaf([1, 3, 4], 7);
    gradcheck(() => firstOutput(decoder.forward(y, memory)), [y, memory, ...decoder.parameters()]);
    const model = new nn.FullTransformer(4, 2, 1, 1, 5, { ...options, activation: "gelu" });
    const source = leaf([1, 3, 4], 1);
    const target = leaf([1, 2, 4], 2);
    gradcheck(() => firstOutput(model.forward(source, target)), [source, target]);
  });
});
