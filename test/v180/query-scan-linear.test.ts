import { describe, expect, it } from "vitest";
import { DataFrame } from "../../src/dataframe";

const frame = () => new DataFrame({ a: [1, 2, 3, 4], b: [4, 3, 2, 1], "x y": [1, 1, 2, 2] });
const rows = (expr: string): unknown[] => frame().query(expr).get("a").toArray();

describe("DataFrame.query connector scan", () => {
  it("splits on every connector form and spacing", () => {
    expect(rows("a > 1 and b > 1")).toEqual([2, 3]);
    expect(rows("a > 1   and   b > 1")).toEqual([2, 3]);
    expect(rows("a > 1\n\tAND\n b > 1")).toEqual([2, 3]);
    expect(rows("a > 1&b > 1")).toEqual([2, 3]);
    expect(rows("a > 1 &&b > 1")).toEqual([2, 3]);
    expect(rows("a == 1 or a == 4")).toEqual([1, 4]);
    expect(rows("a == 1||a == 4")).toEqual([1, 4]);
    expect(rows("a == 1  |  a == 4 and b == 1")).toEqual([1, 4]);
    expect(rows("`x y` == 2 and a > 3")).toEqual([4]);
  });

  it("ignores connectors inside quotes, including after a run of spaces", () => {
    const df = new DataFrame({ s: ["p  and q", "r | s", "t"], n: [1, 2, 3] });
    expect(df.query("s == 'p  and q'").get("n").toArray()).toEqual([1]);
    expect(df.query("s == 'r | s' or n == 3").get("n").toArray()).toEqual([2, 3]);
  });

  // At 1.7.0 the first two inputs needed minutes because every space was rescanned.
  it("handles very long runs of spaces", () => {
    const gap = " ".repeat(400_000);
    expect(rows(`a > 1${gap}!`)).toEqual([]);
    expect(rows(`a > 1${gap}and${gap}b > 1`)).toEqual([2, 3]);
    expect(() => frame().query(`a >${gap}1\n2`)).toThrow(/Invalid query expression/);
    expect(() => frame().eval(`z =${gap}1\n$`)).toThrow();
  });
});
