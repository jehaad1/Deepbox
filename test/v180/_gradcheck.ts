import { expect } from "vitest";
import { GradTensor, noGrad, type Tensor, tensor } from "../../src/ndarray";

/** Deterministic values between -2 and 2 that are at least `gap` away from zero. */
export function values(n: number, seed = 1, gap = 0.05): number[] {
  return Array.from({ length: n }, (_, i) => {
    const x = Math.sin((i + 1) * 12.9898 + seed * 78.233) * 43758.5453;
    const v = (x - Math.floor(x)) * 4 - 2;
    return Math.abs(v) < gap ? v + 2 * gap : v;
  });
}

/** A float64 leaf that needs a gradient. */
export function leaf(shape: readonly number[], seed = 1, map = (v: number): number => v) {
  const n = shape.reduce((a, b) => a * b, 1);
  const flat = tensor(values(n, seed).map(map), { dtype: "float64" });
  return GradTensor.fromTensor(flat.reshape([...shape]), { requiresGrad: true });
}

const dense = (t: Tensor): number[] => Array.from(t.reshape([t.size]).data as Float64Array);

/**
 * Compare the gradients of `sum(w * f())` with central differences for every element of every
 * leaf. `w` holds fixed weights, so no error can cancel in a plain sum. A second backward pass
 * over the same graph must give exactly the same gradients.
 */
export function gradcheck(
  f: () => GradTensor,
  leaves: readonly GradTensor[],
  { eps = 1e-5, tolerance = 1e-7 }: { eps?: number; tolerance?: number } = {}
): void {
  const clear = (): void => {
    for (const x of leaves) {
      x.setRequiresGrad(false);
      x.setRequiresGrad(true);
    }
  };
  for (const x of leaves) expect(x.dtype).toBe("float64");
  clear();
  const out = f();
  expect(out.dtype).toBe("float64");
  const w = values(out.size, 7);
  const seed = tensor(w, { dtype: "float64" }).reshape(out.shape);
  out.backward(seed);
  const first = leaves.map((x) => {
    expect(x.grad?.shape).toEqual(x.shape);
    return dense(x.grad as Tensor);
  });
  clear();
  out.backward(seed);

  const loss = (): number =>
    noGrad(() => dense(f().tensor).reduce((sum, v, i) => sum + v * (w[i] as number), 0));
  leaves.forEach((x, k) => {
    const analytic = first[k] as number[];
    expect(dense(x.grad as Tensor)).toEqual(analytic);
    const data = x.tensor.data as Float64Array;
    const numeric = analytic.map((_, i) => {
      const at = x.tensor.offset + i;
      const keep = data[at] as number;
      data[at] = keep + eps;
      const up = loss();
      data[at] = keep - eps;
      const down = loss();
      data[at] = keep;
      return (up - down) / (2 * eps);
    });
    const worst = analytic.reduce((max, g, i) => {
      const n = numeric[i] as number;
      const error = Math.abs(g - n) / Math.max(1, Math.abs(n));
      return error <= max ? max : error;
    }, 0);
    expect(worst, `leaf ${k}: ${analytic.slice(0, 6)} against ${numeric.slice(0, 6)}`).toBeLessThan(
      tolerance
    );
  });
}
