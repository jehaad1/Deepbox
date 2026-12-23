import { describe, expect, it } from "vitest";
import { withCpuSimdDisabled } from "../../src/core/backend/cpu_simd";
import {
  cholesky,
  eig,
  eigh,
  eigvalsh,
  hessenberg,
  inv,
  lstsq,
  lu,
  norm,
  pinv,
  qr,
  schur,
  svd,
  svdvals,
} from "../../src/linalg";
import { isAllFinite } from "../../src/linalg/_internal";
import { Workspace } from "../../src/linalg/_workspace";
import { dot, eye, sub, type Tensor, tensor, transpose } from "../../src/ndarray";

// The loops of the matrix algorithms run in the accelerator or in TypeScript. Both do the same
// operations in the same order, so results must have the same bits. LU is the exception: in
// TypeScript it multiplies by the reciprocal of the pivot, and fallback-parity.test.ts compares it.

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 2 ** 32 - 0.5;
  };
}

type Entry = (i: number, j: number) => number;

function matrix(m: number, n: number, entry: Entry): Tensor {
  return tensor(
    Array.from({ length: m }, (_, i) => Array.from({ length: n }, (_, j) => entry(i, j))),
    { dtype: "float64" }
  );
}

function kinds(seed: number): Record<string, Entry> {
  const rng = makeRng(seed);
  return {
    dense: () => rng(),
    sparse: () => (rng() < 0.2 ? 0 : rng()),
    banded: (i, j) => (Math.abs(i - j) < 2 ? rng() : 0),
    graded: (i, j) => rng() * 10 ** -((i + j) / 3),
  };
}

function numbers(value: unknown): number[] {
  if (typeof value === "number") return [value];
  if (Array.isArray(value)) return value.flatMap(numbers);
  if (value !== null && typeof value === "object") {
    if ("data" in value) return Array.from(value.data as ArrayLike<number>, Number);
    return Object.values(value).flatMap(numbers);
  }
  return [];
}

/** The results of `run` with and without the accelerator, or the message of its error. */
function bothWays(run: () => unknown): [number[] | string, number[] | string] {
  const attempt = (): number[] | string => {
    try {
      return numbers(run());
    } catch (error) {
      return error instanceof Error ? error.message : String(error);
    }
  };
  return [attempt(), withCpuSimdDisabled(attempt)];
}

const SIZES: readonly (readonly [number, number])[] = [
  [1, 1],
  [2, 2],
  [3, 5],
  [7, 4],
  [9, 9],
  [16, 16],
  [19, 12],
  [21, 21],
  [38, 38],
];

describe("matrix algorithms with and without the accelerator", () => {
  const general: Record<string, (a: Tensor) => unknown> = {
    svd: (a) => svd(a),
    svdvals: (a) => svdvals(a),
    qr: (a) => qr(a),
    "qr complete": (a) => qr(a, "complete"),
    pinv: (a) => pinv(a),
    lstsq: (a) => lstsq(a, tensor(Array.from({ length: a.shape[0] ?? 0 }, (_, i) => i - 3))),
  };
  const square: Record<string, (a: Tensor) => unknown> = {
    hessenberg: (a) => hessenberg(a),
    schur: (a) => schur(a),
    eig: (a) => eig(a, { complex: true }),
  };
  const symmetric: Record<string, (a: Tensor) => unknown> = {
    eigh: (a) => eigh(a),
    eigvalsh: (a) => eigvalsh(a),
  };

  for (const [m, n] of SIZES) {
    it(`gives the same bits for ${m} x ${n}`, () => {
      for (const [kind, entry] of Object.entries(kinds(m * 100 + n))) {
        const a = matrix(m, n, entry);
        const cases = { ...general, ...(m === n ? square : {}) };
        for (const [name, run] of Object.entries(cases)) {
          const [fast, plain] = bothWays(() => run(a));
          expect(fast, `${name} ${kind}`).toEqual(plain);
        }
        if (m !== n) continue;
        const lower = matrix(n, n, entry);
        const s = matrix(n, n, (i, j) => Number(lower.at(Math.max(i, j), Math.min(i, j))));
        for (const [name, run] of Object.entries(symmetric)) {
          const [fast, plain] = bothWays(() => run(s));
          expect(fast, `${name} ${kind}`).toEqual(plain);
        }
      }
    });
  }
});

describe("matrix algorithms reconstruct their input", () => {
  const n = 45;
  const rng = makeRng(5);
  const a = matrix(n, n, () => rng());
  const size = Number(norm(a));
  const close = (x: Tensor, y: Tensor): void => {
    expect(Number(norm(sub(x, y))) / size).toBeLessThan(1e-13);
  };

  it("svd, qr, hessenberg and schur", () => {
    const [U, s, Vt] = svd(a);
    const S = matrix(n, n, (i, j) => (i === j ? Number(s.at(i)) : 0));
    close(dot(dot(U, S), Vt), a);
    const [Q, R] = qr(a);
    close(dot(Q, R), a);
    close(dot(transpose(Q), Q), eye(n, { dtype: "float64" }));
    const [H, P] = hessenberg(a);
    close(dot(dot(P, H), transpose(P)), a);
    const [T, Z] = schur(a);
    close(dot(dot(Z, T), transpose(Z)), a);
  });

  it("lu, inv, cholesky and eigh", () => {
    const [P, L, U] = lu(a);
    close(dot(L, U), dot(P, a));
    const identity = dot(a, inv(a));
    expect(Number(norm(sub(identity, eye(n, { dtype: "float64" }))))).toBeLessThan(1e-11);
    const gram = dot(a, transpose(a));
    const spd = matrix(n, n, (i, j) => Number(gram.at(i, j)) + (i === j ? 1 : 0));
    const C = cholesky(spd);
    close(dot(C, transpose(C)), spd);
    const [w, V] = eigh(spd);
    const D = matrix(n, n, (i, j) => (i === j ? Number(w.at(i)) : 0));
    close(dot(dot(V, D), transpose(V)), spd);
  });
});

describe("cholesky", () => {
  it("names the first pivot that is not positive", () => {
    for (const [n, at] of [
      [20, 0],
      [20, 7],
      [33, 32],
    ] as const) {
      const a = matrix(n, n, (i, j) => (i === j ? (i === at ? -1 : 2) : 0));
      const [fast, plain] = bothWays(() => cholesky(a));
      expect(fast).toContain(`leading minor of order ${at + 1} `);
      expect(plain).toBe(fast);
    }
  });
});

describe("Workspace", () => {
  it("stays inside the ranges it is given", () => {
    const run = (n: number, rows: number): number[] => {
      const stride = n + 3;
      const work = new Workspace(400);
      const x = work.x;
      const rng = makeRng(n * 31 + rows);
      for (let i = 0; i < 400; i++) x[i] = rng();
      work.combine(1, 100, stride, rows, n, 40);
      work.outer(1, 60, 100, stride, rows, n);
      work.dots(20, 100, stride, rows, n, 80);
      work.rotate(41, 61, n, 0.6, 0.8);
      work.reflectRows(200, stride, n, 0.5, 0.25, 2, 1, 3, 0.1);
      work.reflectColumns(301, 7, rows, 0.5, 0.25, 2, 3, 0.1);
      return Array.from(x.subarray(0, 400));
    };
    for (let n = 1; n <= 11; n++) {
      for (let rows = 0; rows <= 9; rows++) {
        const [fast, plain] = bothWays(() => run(n, rows));
        expect(fast, `${n} ${rows}`).toEqual(plain);
      }
    }
  });
});

describe("isAllFinite", () => {
  it("finds a value that is not finite at any position", () => {
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      for (let n = 1; n < 10; n++) {
        for (let at = 0; at < n; at++) {
          const data = new Float64Array(n + 2).fill(Number.MAX_VALUE);
          data[at + 1] = bad;
          expect(isAllFinite(data, 1, n)).toBe(false);
          expect(isAllFinite(data, at + 2, n - at)).toBe(true);
        }
      }
    }
    expect(isAllFinite(new Float64Array([0, -0, -1, 5e-324]))).toBe(true);
    expect(isAllFinite(new Float64Array(0))).toBe(true);
  });
});
