import { describe, expect, it } from "vitest";
import { NearestNeighbors } from "../../src/ml";
import { tensor } from "../../src/ndarray";

// The search leaves samples early that are too far away, and picks between few and all features by
// what a probe query cost. Every kind of data has to give what sorting all distances gives.

let state = 7;
const random = (): number => {
  state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
  return state / 2 ** 32;
};

const DATA: Record<string, (row: number, column: number) => number> = {
  random: () => random(),
  clusters: (row) => (row % 3) * 20 + random(),
  sorted: (row) => row + random() / 10,
  waves: (row, column) => Math.sin(row * 7 + column * 3),
  // Many equal distances, where the order of the samples decides
  ties: () => Math.floor(random() * 2),
};

describe("nearest neighbors", () => {
  for (const [name, value] of Object.entries(DATA)) {
    it(`are those of a full sort for ${name} data`, () => {
      for (const d of [1, 2, 3, 4, 9, 40]) {
        const n = 131;
        const rows = Array.from({ length: n }, (_, i) =>
          Array.from({ length: d }, (_, j) => value(i, j))
        );
        const model = new NearestNeighbors({ nNeighbors: 6 }).fit(
          tensor(rows, { dtype: "float64" })
        );
        for (const own of [false, true]) {
          const { distances, indices } = own
            ? model.kneighbors()
            : model.kneighbors(tensor(rows, { dtype: "float64" }));
          for (let i = 0; i < n; i++) {
            const expected = rows
              .map((row, index) => {
                let sum = 0;
                for (let j = 0; j < d; j++) {
                  const difference = (rows[i]?.[j] ?? 0) - (row[j] ?? 0);
                  sum += difference * difference;
                }
                return { index, distance: Math.sqrt(sum), sum };
              })
              .filter(({ index }) => !own || index !== i)
              .sort((a, b) => a.sum - b.sum || a.index - b.index)
              .slice(0, 6);
            const label = `${name}, ${d} features, query ${i}`;
            const at = [0, 1, 2, 3, 4, 5];
            expect(
              at.map((k) => Number(indices.at(i, k))),
              label
            ).toEqual(expected.map((e) => e.index));
            expect(
              at.map((k) => Number(distances.at(i, k))),
              label
            ).toEqual(expected.map((e) => e.distance));
          }
        }
      }
    });
  }
});
