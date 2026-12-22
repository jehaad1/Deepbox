import { describe, expect, it } from "vitest";
import { DataValidationError } from "../../src/core";
import { DataFrame, readXlsx } from "../../src/dataframe";
import { parseCSV } from "../../src/datasets";
import { parseHexColorToRGBA } from "../../src/plot/utils/colors";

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

// At 1.7.0 each of these inputs needed minutes or more, because the expression that checks a
// number or a color tried every way to divide the run of digits or spaces.
describe("number and color patterns", () => {
  const digits = "1".repeat(400_000);
  const texts = ["1", "1.", "1.5", ".5", "-2e3", "+1.e-2", "1e", ".", "1.2.3", "0x1", "e5", ""];
  const numeric = [true, true, true, true, true, true, false, false, false, false, false, false];

  it("reject a long run of digits followed by text", () => {
    const df = new DataFrame({ a: [`${digits}x`] });
    expect(() => df.astype("a", "number", { errors: "raise" })).toThrow(DataValidationError);
    expect(() => parseCSV(`a,b\n1,${digits}x\n`)).toThrow(/Non-numeric value/);
    // Text that is not a color reads as black.
    expect(parseHexColorToRGBA(`rgb(${digits}x, 1, 1)`)).toEqual({ r: 0, g: 0, b: 0, a: 255 });
  });

  it("reject a long run of spaces in a color", () => {
    expect(parseHexColorToRGBA(`rgb(${" ".repeat(400_000)}x`)).toEqual({
      r: 0,
      g: 0,
      b: 0,
      a: 255,
    });
    expect(parseHexColorToRGBA("rgb( 1 , 2 / 3 )")).toEqual({ r: 1, g: 2, b: 3, a: 255 });
  });

  it("accept the same numbers as before", () => {
    const accepted = texts.map((text) => {
      try {
        parseCSV(`a,b\n1,${text}\n`);
        return true;
      } catch {
        return false;
      }
    });
    expect(accepted).toEqual(numeric);
  });

  it("readXlsx handles long digit runs in cells and in the sheet range", () => {
    const sheet =
      `<worksheet><dimension ref="A1:${digits}x"/><sheetData>` +
      `<row r="1"><c r="A1" t="str"><v>a</v></c></row><row r="2"><c r="A2"><v>${digits}x</v></c></row>` +
      `<row r="3"/></sheetData></worksheet>`;
    const read = readXlsx(storedZip("xl/worksheets/sheet1.xml", ascii(sheet)));
    expect(read.data).toEqual([{ a: `${digits}x` }]);
  });
});

/** A zip archive with one stored entry. */
function storedZip(name: string, data: Uint8Array): Uint8Array {
  const local = new Uint8Array(30 + name.length);
  const l = new DataView(local.buffer);
  l.setUint32(0, 0x04034b50, true);
  l.setUint32(18, data.length, true);
  l.setUint32(22, data.length, true);
  l.setUint16(26, name.length, true);
  local.set(ascii(name), 30);
  const central = new Uint8Array(46 + name.length);
  const c = new DataView(central.buffer);
  c.setUint32(0, 0x02014b50, true);
  c.setUint32(20, data.length, true);
  c.setUint32(24, data.length, true);
  c.setUint16(28, name.length, true);
  central.set(ascii(name), 46);
  const end = new Uint8Array(22);
  const e = new DataView(end.buffer);
  e.setUint32(0, 0x06054b50, true);
  e.setUint16(8, 1, true);
  e.setUint16(10, 1, true);
  e.setUint32(12, central.length, true);
  e.setUint32(16, local.length + data.length, true);
  return join([local, data, central, end]);
}
