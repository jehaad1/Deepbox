import { describe, expect, it } from "vitest";
import { rowProducts, squaredDistances } from "../../src/ml/_distances";

function values(n: number, seed: number): Float64Array {
  let s = seed;
  return Float64Array.from({ length: n }, () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 2 ** 31 - 1;
  });
}

describe("distances and products of one vector with many rows", () => {
  it("have the same bits as sums over one row at a time", () => {
    for (let n = 0; n <= 9; n++) {
      for (const d of [1, 2, 3, 7, 20]) {
        const rows = values(n * d, n + 1);
        const q = values(d + 2, d + 50);
        const distances = new Float64Array(n + 1).fill(7);
        const products = new Float64Array(n + 1).fill(7);
        squaredDistances(q, 2, rows, n, d, distances);
        rowProducts(q, 2, rows, n, d, products);
        for (let i = 0; i < n; i++) {
          let distance = 0;
          let product = 0;
          for (let k = 0; k < d; k++) {
            const a = q[2 + k] as number;
            const b = rows[i * d + k] as number;
            distance += (a - b) * (a - b);
            product += a * b;
          }
          expect(distances[i]).toBe(distance);
          expect(products[i]).toBe(product);
        }
        // Nothing is written past the last row.
        expect(distances[n]).toBe(7);
        expect(products[n]).toBe(7);
      }
    }
  });
});
