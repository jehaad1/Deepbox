import { describe, expect, it } from "vitest";
import { DataValidationError } from "../../src/core";
import { readParquet } from "../../src/dataframe";

const ascii = (text: string): Uint8Array => new TextEncoder().encode(text);

function join(parts: readonly Uint8Array[]): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}

describe("readParquet row count", () => {
  // Minimal Thrift compact protocol writer.
  const varint = (n: number): number[] => {
    const out: number[] = [];
    let rest = n;
    while (rest >= 128) {
      out.push((rest % 128) + 128);
      rest = Math.floor(rest / 128);
    }
    return [...out, rest];
  };
  const int = (n: number): number[] => varint(n * 2);
  const text = (s: string): number[] => [...varint(s.length), ...ascii(s)];

  /** A file of one optional column whose metadata declares `rows` nulls. */
  function nullColumn(rows: number, pageValues: number): Uint8Array {
    // Definition levels: one run of `pageValues` zeros.
    const run = [...varint(pageValues * 2), 0];
    const payload = [run.length, 0, 0, 0, ...run];
    // PageHeader { type 0, sizes, DataPageHeader { num_values, encodings } }
    const page = [
      ...[0x15, ...int(0), 0x15, ...int(payload.length), 0x15, ...int(payload.length)],
      ...[0x2c, 0x15, ...int(pageValues), 0x15, ...int(0), 0x15, ...int(3), 0x15, ...int(3), 0, 0],
      ...payload,
    ];
    const schema = [
      ...[0x2c, 0x48, ...text("root"), 0x15, ...int(1), 0], // name, num_children
      ...[0x15, ...int(1), 0x25, ...int(1), 0x18, ...text("a"), 0], // INT32, OPTIONAL, name
    ];
    const chunkMeta = [
      ...[0x15, ...int(1), 0x19, 0x15, ...int(0), 0x19, 0x18, ...text("a"), 0x15, ...int(0)],
      ...[0x16, ...int(rows), 0x16, ...int(page.length), 0x16, ...int(page.length)],
      ...[0x26, ...int(4), 0],
    ];
    const footer = [
      ...[0x15, ...int(1), 0x19, ...schema, 0x16, ...int(rows), 0x19, 0x1c],
      ...[0x19, 0x1c, 0x26, ...int(4), 0x1c, ...chunkMeta, 0], // columns
      ...[0x16, ...int(page.length), 0x16, ...int(rows), 0, 0],
    ];
    const length = new Uint8Array(4);
    new DataView(length.buffer).setUint32(0, footer.length, true);
    return join([
      ascii("PAR1"),
      new Uint8Array(page),
      new Uint8Array(footer),
      length,
      ascii("PAR1"),
    ]);
  }

  it("reads a run of nulls", () => {
    expect(readParquet(nullColumn(3, 3))).toEqual({
      columns: ["a"],
      data: [{ a: null }, { a: null }, { a: null }],
    });
  });

  it("rejects a count that no array can hold before decoding", () => {
    for (const rows of [2 ** 27 + 1, 2 ** 33]) {
      const file = nullColumn(rows, 4);
      expect(file.length).toBeLessThan(200);
      expect(() => readParquet(file)).toThrow(DataValidationError);
      expect(() => readParquet(file)).toThrow(/more than the 134217728 this reader can return/);
    }
  });
});
