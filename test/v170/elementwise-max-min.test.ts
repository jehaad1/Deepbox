import { describe, expect, it } from "vitest";
import {
  GradTensor,
  maximum,
  minimum,
  parameter,
  type Tensor,
  Tensor as TensorClass,
  tensor,
} from "../../src/ndarray";

// In 1.7.0 the element-wise float32 kernels were bound to the max and min reductions: from 1024
// elements the first operand came back unchanged, and large inputs read past the WASM memory.

const SIZES = [1, 1023, 1024, 1025, 1026, 1027, 4096, 100_000, 300_001];

function operands(size: number): [Float32Array, Float32Array] {
  const a = Float32Array.from({ length: size }, (_, i) => (i % 7) - 3);
  const b = Float32Array.from({ length: size }, (_, i) => ((i * 3) % 5) - 2);
  const special = [Number.NaN, 0, -0, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, 1];
  for (let i = 0; i < Math.min(36, size); i++) {
    a[i] = special[i % 6] as number;
    b[i] = special[Math.floor(i / 6)] as number;
  }
  return [a, b];
}

/** Compares with Object.is, so NaN equals NaN and 0 differs from -0. */
function mismatches(actual: Tensor, expected: (i: number) => number): number {
  const data = actual.data as Float32Array;
  let count = 0;
  for (let i = 0; i < actual.size; i++) {
    if (!Object.is(data[actual.offset + i], Math.fround(expected(i)))) count++;
  }
  return count;
}

describe("element-wise maximum and minimum", () => {
  for (const dtype of ["float32", "float64"] as const) {
    it(`compare both ${dtype} operands at every size`, () => {
      for (const size of SIZES) {
        const [a, b] = operands(size);
        const ta = tensor(Array.from(a), { dtype });
        const tb = tensor(Array.from(b), { dtype });
        const max = (i: number) => Math.max(a[i] as number, b[i] as number);
        const min = (i: number) => Math.min(a[i] as number, b[i] as number);
        expect(mismatches(maximum(ta, tb), max)).toBe(0);
        expect(mismatches(minimum(ta, tb), min)).toBe(0);
        expect(mismatches(ta.maximum(tb), max)).toBe(0);
        expect(mismatches(ta.minimum(tb), min)).toBe(0);
      }
    });
  }

  it("compare both operands of offset views", () => {
    const [a, b] = operands(5000);
    // slice() copies, so build the views on the shared buffers directly.
    const view = (data: Float32Array, offset: number): Tensor =>
      TensorClass.fromTypedArray({ data, shape: [4000], dtype: "float32", device: "cpu", offset });
    const ta = view(a, 100);
    const tb = view(b, 700);
    expect([ta.offset, tb.offset]).toEqual([100, 700]);
    const at = (i: number): [number, number] => [a[i + 100] as number, b[i + 700] as number];
    expect(mismatches(maximum(ta, tb), (i) => Math.max(...at(i)))).toBe(0);
    expect(mismatches(minimum(ta, tb), (i) => Math.min(...at(i)))).toBe(0);
  });

  it("send the gradient to the operand that was selected", () => {
    const size = 2048;
    const a = parameter(tensor(Float32Array.from({ length: size }, (_, i) => i % 2)));
    const b = parameter(tensor(new Float32Array(size).fill(0.5)));
    const out = a.maximum(b);
    expect(out).toBeInstanceOf(GradTensor);
    expect(mismatches(out.tensor, (i) => (i % 2 === 1 ? 1 : 0.5))).toBe(0);
    out.sum().backward();
    expect(mismatches(a.grad as Tensor, (i) => i % 2)).toBe(0);
    expect(mismatches(b.grad as Tensor, (i) => 1 - (i % 2))).toBe(0);
  });
});
