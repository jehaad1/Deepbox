import { describe, expect, it } from "vitest";
import { GradTensor, noGrad, type Tensor } from "../../src/ndarray";
import { stackGrad } from "../../src/ndarray/autograd";
import * as nn from "../../src/nn";
import { randn, setSeed } from "../../src/random";

type Kind = "tanh" | "relu" | "lstm" | "gru";
type State = { h: GradTensor; c: GradTensor | null };
type Layer = nn.RNN | nn.LSTM | nn.GRU;

const f32 = { dtype: "float32" } as const;
const bits = (t: Tensor | null): Uint32Array =>
  new Uint32Array(Float32Array.from((t as Tensor).flatten().toArray() as number[]).buffer);

function input(shape: number[]): GradTensor {
  return GradTensor.fromTensor(randn(shape, f32), { requiresGrad: true });
}

function build(kind: Kind, features: number, hidden: number, options: object): Layer {
  if (kind === "lstm") return new nn.LSTM(features, hidden, options);
  if (kind === "gru") return new nn.GRU(features, hidden, options);
  return new nn.RNN(features, hidden, { ...options, nonlinearity: kind });
}

/** The textbook cells written with tensor operations, one graph node per operation. */
function step(kind: Kind, x: GradTensor, s: State, p: (name: string) => GradTensor | undefined) {
  const line = (v: GradTensor, w: string): GradTensor => {
    const y = v.matmul((p(`weight_${w}`) as GradTensor).transpose());
    const b = p(`bias_${w}`);
    return b === undefined ? y : y.add(b);
  };
  const H = s.h.shape[1] as number;
  const part = (v: GradTensor, i: number) => v.slice({}, { start: i * H, end: (i + 1) * H });
  const a = line(x, "ih");
  const b = line(s.h, "hh");
  if (kind === "tanh" || kind === "relu") {
    const sum = a.add(b);
    return { h: kind === "tanh" ? sum.tanh() : sum.relu(), c: null };
  }
  if (kind === "lstm") {
    const gates = a.add(b);
    const [i, f, g, o] = [
      part(gates, 0).sigmoid(),
      part(gates, 1).sigmoid(),
      part(gates, 2).tanh(),
      part(gates, 3).sigmoid(),
    ];
    const c = f.mul(s.c as GradTensor).add(i.mul(g));
    return { h: o.mul(c.tanh()), c };
  }
  const r = part(a, 0).add(part(b, 0)).sigmoid();
  const z = part(a, 1).add(part(b, 1)).sigmoid();
  const n = part(a, 2)
    .add(r.mul(part(b, 2)))
    .tanh();
  const one = GradTensor.scalar(1);
  return { h: one.sub(z).mul(n).add(z.mul(s.h)), c: null };
}

function reference(kind: Kind, layer: Layer, x: GradTensor, s0: State, reverse: boolean) {
  const named = new Map([...layer.namedParameters()]);
  const steps = x.shape[1] as number;
  const outputs: GradTensor[] = new Array(steps);
  let s = s0;
  for (let k = 0; k < steps; k++) {
    const t = reverse ? steps - 1 - k : k;
    s = step(kind, x.slice({}, t), s, (name) =>
      named.get(`${name}_l0${reverse ? "_reverse" : ""}`)
    );
    outputs[t] = s.h;
  }
  return { output: stackGrad(outputs).transpose([1, 0, 2]), ...s };
}

const KINDS = ["tanh", "relu", "lstm", "gru"] as const;

describe("fused recurrent kernels give the bits of the composed cells", () => {
  // Below and above the sizes at which the products and the activations use SIMD kernels.
  const SIZES = [
    [1, 1, 2, 2],
    [2, 3, 3, 4],
    [5, 4, 7, 9],
    [16, 6, 16, 32],
    [3, 9, 40, 33],
  ] as const;

  for (const kind of KINDS) {
    it.each(SIZES)(`${kind}: batch %i, %i steps, %i features, %i units`, (batch, steps, f, h) => {
      for (const bias of [true, false]) {
        setSeed(batch * 100 + h);
        const layer = build(kind, f, h, { bias });
        const x = input([batch, steps, f]);
        const h0 = input([1, batch, h]);
        const c0 = input([1, batch, h]);
        const states = kind === "lstm" ? [h0, c0] : [h0];
        const leaves = [x, ...states, ...layer.parameters()];
        const weights = randn([batch, steps, h], f32);
        const run = (fused: boolean): Uint32Array[] => {
          for (const p of leaves) {
            p.setRequiresGrad(false);
            p.setRequiresGrad(true);
          }
          let output: GradTensor;
          let finals: GradTensor[];
          if (fused) {
            const [out, state] = layer.forwardWithState(x, ...(states as [GradTensor]));
            output = out as GradTensor;
            finals = [state].flat() as GradTensor[];
          } else {
            const first = { h: h0.slice(0), c: kind === "lstm" ? c0.slice(0) : null };
            const all = reference(kind, layer, x, first, false);
            output = all.output;
            finals = [all.h, all.c].filter((s) => s !== null).map((s) => s.unsqueeze(0));
          }
          const loss = finals.reduce(
            (sum, s) => sum.add(s.mul(s).sum()),
            output.mul(weights).sum()
          );
          loss.backward();
          loss.backward();
          return [output, ...finals]
            .map((t) => bits(t.tensor))
            .concat(leaves.map((p) => bits(p.grad)));
        };
        const got = run(true);
        const want = run(false);
        expect(got.length).toBe(want.length);
        got.forEach((g, i) => {
          expect(g, `result ${i}`).toEqual(want[i]);
        });
      }
    });

    it(`${kind}: the backward direction, frozen inputs and noGrad`, () => {
      setSeed(3);
      const layer = build(kind, 6, 8, { bidirectional: true });
      const x = GradTensor.fromTensor(randn([4, 5, 6], f32));
      const zero = () => GradTensor.fromTensor(randn([4, 8], f32).mul(0));
      const out = layer.forward(x) as GradTensor;
      out.mul(out).sum().backward();
      const names = [...layer.namedParameters()];
      const got = names.map(([, p]) => bits(p.grad));
      for (const [, p] of names) p.setRequiresGrad(false);
      for (const [, p] of names) p.setRequiresGrad(true);
      [false, true].forEach((reverse, i) => {
        const { output } = reference(kind, layer, x, { h: zero(), c: zero() }, reverse);
        expect(bits(output.tensor)).toEqual(
          bits(out.tensor.slice({}, {}, { start: 8 * i, end: 8 * i + 8 }))
        );
        output.mul(output).sum().backward();
      });
      expect(x.grad).toBeNull();
      names.forEach(([name, p], i) => {
        expect(bits(p.grad), name).toEqual(got[i]);
      });
      const plain = noGrad(() => layer.forward(x)) as GradTensor;
      expect(plain.requiresGrad).toBe(false);
      expect(bits(plain.tensor)).toEqual(bits(out.tensor));
    });

    it(`${kind}: changing the input or the output does not change saved data`, () => {
      setSeed(4);
      const layer = build(kind, 4, 5, { batchFirst: false });
      const grads = [false, true].map((change) => {
        const x = GradTensor.fromTensor(randn([3, 2, 4], f32).mul(0).add(0.5), {
          requiresGrad: true,
        });
        for (const p of layer.parameters()) p.zeroGrad();
        const out = layer.forward(x) as GradTensor;
        const loss = out.sum();
        if (change) {
          (x.tensor.data as Float32Array).fill(9);
          (out.tensor.data as Float32Array).fill(9);
        }
        loss.backward();
        return [x, ...layer.parameters()].map((p) => bits(p.grad));
      });
      expect(grads[1]).toEqual(grads[0]);
    });
  }

  it("handles weights that are computed, as SpectralNorm does", () => {
    setSeed(5);
    const inner = new nn.RNN(4, 6);
    const layer = new nn.SpectralNorm(inner, "weight_hh_l0", 30);
    const x = input([3, 5, 4]);
    layer.forward(x);
    layer.eval();
    const out = layer.forward(x) as GradTensor;
    out.sum().backward();
    const got = [...layer.parameters()].map((p) => (p.grad as Tensor).flatten().toArray());
    // Central differences in float32 are rough, but an overwritten gradient is far off.
    [...layer.parameters()].forEach((p, k) => {
      const data = p.tensor.data as Float32Array;
      const at = p.tensor.offset + 1;
      const keep = data[at] as number;
      const sum = (v: number): number => {
        data[at] = v;
        const total = noGrad(() => layer.forward(x) as GradTensor).tensor.sum();
        data[at] = keep;
        return Number(total.item());
      };
      const numeric = (sum(keep + 0.01) - sum(keep - 0.01)) / 0.02;
      expect(Math.abs(numeric - ((got[k] as number[])[1] as number))).toBeLessThan(
        0.02 * Math.max(1, Math.abs(numeric))
      );
    });
  });
});
