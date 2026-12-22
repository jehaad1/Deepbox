import { deflateRawSync, gzipSync } from "node:zlib";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DeepboxError, fromJSON, toJSON } from "../../src/core";
import { DataFrame, readParquet, readXlsx, writeParquet, writeXlsx } from "../../src/dataframe";
import { fetchCIFAR10, fetchIMDB, fetchMNIST, parseCSV } from "../../src/datasets";
import { decompressGzip, extractTarFiles } from "../../src/datasets/_archive";

// Seeded mutations of valid files. A reader must return a value or raise a Deepbox error: never a
// raw TypeError or RangeError, and never hang. Every fetch is mocked.

afterEach(() => {
  vi.unstubAllGlobals();
});

type Random = (below: number) => number;

/** Mulberry32, so a failure can be repeated from its seed. */
function randomFrom(seed: number): Random {
  let state = seed >>> 0;
  return (below) => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return Math.floor((((t ^ (t >>> 14)) >>> 0) / 2 ** 32) * below);
  };
}

const EDGE_BYTES = [0x00, 0x01, 0x7f, 0x80, 0xff, 0x20, 0x22, 0x2c, 0x0a, 0x30, 0x37, 0x39];

/** Apply one to four random edits: replace, flip, delete, repeat, insert, cut or fill bytes. */
function mutate(source: Uint8Array, random: Random): Uint8Array<ArrayBuffer> {
  let bytes = Array.from(source);
  for (let edits = 1 + random(4); edits > 0; edits--) {
    const at = random(bytes.length + 1);
    const span = 1 + random(random(4) === 0 ? 200 : 8);
    const edge = EDGE_BYTES[random(EDGE_BYTES.length)] as number;
    switch (random(7)) {
      case 0:
        if (at < bytes.length) bytes[at] = random(256);
        break;
      case 1:
        if (at < bytes.length) bytes[at] = (bytes[at] as number) ^ (1 << random(8));
        break;
      case 2:
        bytes.splice(at, span);
        break;
      case 3:
        bytes.splice(at, 0, ...bytes.slice(at, at + span));
        break;
      case 4:
        bytes.splice(at, 0, ...Array.from({ length: span }, () => random(256)));
        break;
      case 5:
        bytes = bytes.slice(0, at);
        break;
      default:
        for (let i = at; i < Math.min(bytes.length, at + span); i++) bytes[i] = edge;
    }
  }
  return new Uint8Array(bytes);
}

const TOKENS = [
  ...['"', "'", ",", "\n", "\r", "{", "}", "[", "]", ":", "\\", "\0", "\ufeff", "\ud800", "é"],
  ...["null", "true", "NaN", "-0", "1e999", "-1", "0.5", "1e21", "9007199254740993", '""'],
  ...['"__proto__"', '"constructor"', '"__type"', '"__bigint"', '"__number"', '"length"'],
  ...['{"__bigint":"12"}', '{"__number":"-0"}', "[[[[", "{}", "[]", '"shape":[-1]'],
];

/** The same for text, inserting and replacing whole tokens as well as single characters. */
function mutateText(source: string, random: Random): string {
  let text = source;
  for (let edits = 1 + random(4); edits > 0; edits--) {
    const at = random(text.length + 1);
    const span = random(random(4) === 0 ? 80 : 6);
    const token = TOKENS[random(TOKENS.length)] as string;
    switch (random(4)) {
      case 0:
        text = text.slice(0, at) + token + text.slice(at);
        break;
      case 1:
        text = text.slice(0, at) + token + text.slice(at + span);
        break;
      case 2:
        text = text.slice(0, at) + text.slice(at + span);
        break;
      default:
        text = text.slice(0, at + span) + text.slice(at);
    }
  }
  return text;
}

const describeError = (seed: number, err: unknown): string =>
  `seed ${seed}: ${err instanceof Error ? (err.stack ?? err.message) : String(err)}`;

/** Run `read` for every seed and return the first error that is not a Deepbox error. */
function firstRawError(count: number, read: (random: Random) => unknown): string | null {
  for (let seed = 1; seed <= count; seed++) {
    try {
      read(randomFrom(seed));
    } catch (err) {
      if (!(err instanceof DeepboxError)) return describeError(seed, err);
    }
  }
  return null;
}

async function firstRawRejection(
  count: number,
  read: (random: Random) => Promise<unknown>
): Promise<string | null> {
  for (let seed = 1; seed <= count; seed++) {
    try {
      await read(randomFrom(seed));
    } catch (err) {
      if (!(err instanceof DeepboxError)) return describeError(seed, err);
    }
  }
  return null;
}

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

function tarOf(entries: readonly (readonly [string, Uint8Array, string?])[]): Uint8Array {
  const parts: Uint8Array[] = [];
  for (const [name, data, type = "0"] of entries) {
    const header = new Uint8Array(512);
    header.set(ascii(name), 0);
    header.set(ascii(`${data.length.toString(8).padStart(11, "0")}\0`), 124);
    header.set(ascii(type), 156);
    header.set(ascii("ustar\u000000"), 257);
    const body = new Uint8Array(Math.ceil(data.length / 512) * 512);
    body.set(data);
    parts.push(header, body);
  }
  return join([...parts, new Uint8Array(1024)]);
}

const TAR = tarOf([
  ["././@LongLink", ascii("aclImdb/train/neg/0_1.txt\0"), "L"],
  ["short", ascii("bad film")],
  ["PaxHeader", ascii("34 path=aclImdb/train/pos/0_9.txt\n"), "x"],
  ["short", ascii("good film")],
  ["aclImdb/", new Uint8Array(0), "5"],
  ["aclImdb/test/pos/1_8.txt", ascii("fine")],
]);

const ROWS = [
  { id: 1, name: "ann, a", score: 0.5, ok: true, day: new Date(0) },
  { id: 2, name: null, score: Number.NaN, ok: false, day: new Date(86_400_000) },
  { id: 2 ** 40, name: 'q"é', score: -0, ok: null, day: null },
];
const COLUMNS = ["id", "name", "score", "ok", "day"];
const CSV = 'id,name,"sc ore"\n1,"a, ""b""",0.5\n2,NA,1e3\r\n\n-007,true,\n3,"x\ny",Infinity\n';

describe("text parsers on mutated input", () => {
  it("DataFrame.fromCsvString", () => {
    const run = (random: Random): void => {
      const df = DataFrame.fromCsvString(mutateText(CSV, random), {
        hasHeader: random(2) === 0,
        skipRows: random(3),
      });
      // What was read must also survive a round trip.
      DataFrame.fromCsvString(df.toCsvString(), { hasHeader: true });
    };
    expect(firstRawError(4000, run)).toBeNull();
  });

  it("parseCSV", () => {
    const numeric = 'a,b,"c"\n1,-2.5,3e4\n4,".5",6\n';
    expect(
      firstRawError(4000, (random) =>
        parseCSV(mutateText(numeric, random), { header: random(2) === 0 })
      )
    ).toBeNull();
  });

  it("DataFrame.fromJsonString", () => {
    const json = new DataFrame({ a: [1, null, "x"], "b c": [true, 2.5, null] }).toJsonString();
    expect(
      firstRawError(4000, (random) => DataFrame.fromJsonString(mutateText(json, random)).toArray())
    ).toBeNull();
  });

  it("fromJSON", () => {
    const tensor = { data: [1, -0, Number.NaN, 12n], shape: [2, 2], dtype: "float64" };
    const payloads = [
      toJSON({ __type: "Tensor", ...tensor }),
      toJSON({ __type: "ModuleState", parameters: { "0.w": tensor }, buffers: { n: tensor } }),
      toJSON({
        __type: "Estimator",
        className: "Ridge",
        params: { alpha: 1 },
        state: { coef: [1, 2] },
      }),
    ];
    const run = (random: Random): void => {
      const text = mutateText(payloads[random(payloads.length)] as string, random);
      const once = fromJSON(text);
      // A payload that is accepted can be written and read again.
      expect(fromJSON(toJSON(once))).toEqual(once);
    };
    expect(firstRawError(6000, run)).toBeNull();
    // Deep nesting ends in a Deepbox error, not in a stack overflow.
    const deep = `{"__type":"Estimator","className":"X","params":{"p":${"[".repeat(200_000)}`;
    expect(() => fromJSON(deep)).toThrow(DeepboxError);
    expect(() => fromJSON(`${deep}${"]".repeat(200_000)}},"state":{}}`)).toThrow(DeepboxError);
  });
});

describe("binary parsers on mutated input", () => {
  it("readParquet", () => {
    const file = writeParquet(COLUMNS, ROWS);
    expect(firstRawError(4000, (random) => readParquet(mutate(file, random)))).toBeNull();
  });

  it("readXlsx, for the archive and for the sheet inside it", () => {
    const rows = ROWS.map((row) => ({ ...row, day: row.day?.toISOString() ?? null }));
    const file = writeXlsx(COLUMNS, rows);
    expect(firstRawError(2500, (random) => readXlsx(mutate(file, random)))).toBeNull();

    const sheet =
      '<worksheet><dimension ref="A1:C3"/><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c>' +
      '<c r="B1" t="inlineStr"><is><r><t>b &amp; &#x41;</t></r></is></c></row><row r="2">' +
      '<c r="A2"><v>1.5</v></c><c r="C2" t="b"><v>1</v></c></row><row r="3"/></sheetData></worksheet>';
    const shared = "<sst><si><t>head</t></si><si><rPh><t>x</t></rPh><t>y</t></si></sst>";
    const run = (random: Random): void => {
      const inner = random(3) === 0;
      readXlsx(
        zipOf([
          ["xl/sharedStrings.xml", ascii(inner ? mutateText(shared, random) : shared)],
          ["xl/worksheets/sheet1.xml", ascii(inner ? sheet : mutateText(sheet, random))],
        ])
      );
    };
    expect(firstRawError(4000, run)).toBeNull();
  });

  it("extractTarFiles", () => {
    expect(extractTarFiles(TAR).map((f) => f.name)).toEqual([
      "aclImdb/train/neg/0_1.txt",
      "aclImdb/train/pos/0_9.txt",
      "aclImdb/test/pos/1_8.txt",
    ]);
    const run = (random: Random): void => {
      const bytes = mutate(TAR, random);
      // Aim half of the runs at the header fields that steer the reader.
      if (random(2) === 0) {
        const header = 512 * random(Math.floor(bytes.length / 512) + 1);
        for (let i = 0; i < 3; i++) bytes[header + 124 + random(33)] = random(256);
      }
      let total = 0;
      for (const file of extractTarFiles(bytes)) total += file.data.length;
      expect(total).toBeLessThanOrEqual(bytes.length);
    };
    expect(firstRawError(4000, run)).toBeNull();
  });

  it("decompressGzip never returns more than its limit", async () => {
    const plain = ascii("deepbox ".repeat(500));
    const gz = gzipSync(plain);
    let accepted = 0;
    for (let seed = 1; seed <= 400; seed++) {
      const out = await decompressGzip(mutate(gz, randomFrom(seed)), plain.length).catch(
        (err: unknown) => err
      );
      if (out instanceof Uint8Array) {
        accepted++;
        expect(out.length).toBeLessThanOrEqual(plain.length);
      } else {
        expect(out).toBeInstanceOf(Error);
      }
    }
    // The checksum catches nearly every change.
    expect(accepted).toBeLessThan(200);
  });
});

describe("dataset loaders on mutated downloads", () => {
  const serve = (files: Record<string, () => Uint8Array<ArrayBuffer>>): void => {
    vi.stubGlobal("fetch", async (url: string) => {
      const key = Object.keys(files).find((name) => url.endsWith(name)) as string;
      return new Response((files[key] as () => Uint8Array<ArrayBuffer>)());
    });
  };

  it("fetchIMDB", async () => {
    const run = (random: Random): Promise<unknown> => {
      const inside = random(3) > 0;
      const gz = gzipSync(inside ? mutate(TAR, random) : TAR);
      serve({ "a.tar.gz": () => (inside ? new Uint8Array(gz) : mutate(gz, random)) });
      return fetchIMDB({ archiveUrl: "https://m.test/a.tar.gz" });
    };
    expect(await firstRawRejection(400, run)).toBeNull();
  });

  it("fetchMNIST and fetchCIFAR10", async () => {
    const images = join([
      new Uint8Array([0, 0, 8, 3, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2]),
      new Uint8Array(8).fill(9),
    ]);
    const labels = new Uint8Array([0, 0, 8, 1, 0, 0, 0, 2, 3, 4]);
    const batch = new Uint8Array(3073 * 2);
    const cifar = tarOf([["cifar-10-batches-bin/test_batch.bin", batch]]);
    const run = async (random: Random): Promise<unknown> => {
      serve({
        "images-idx3-ubyte.gz": () => new Uint8Array(gzipSync(mutate(images, random))),
        "labels-idx1-ubyte.gz": () =>
          new Uint8Array(gzipSync(random(2) ? labels : mutate(labels, random))),
        "cifar-10-binary.tar.gz": () => new Uint8Array(gzipSync(mutate(cifar, random))),
      });
      return random(2) === 0
        ? fetchMNIST({ baseUrl: "https://m.test/" })
        : fetchCIFAR10({ baseUrl: "https://m.test/", split: "test" });
    };
    expect(await firstRawRejection(400, run)).toBeNull();
  });
});

/** A zip archive with deflated entries. */
function zipOf(entries: readonly (readonly [string, Uint8Array])[]): Uint8Array {
  const parts: Uint8Array[] = [];
  const directory: Uint8Array[] = [];
  let offset = 0;
  for (const [name, data] of entries) {
    const packed = deflateRawSync(data);
    const local = new Uint8Array(30 + name.length);
    const l = new DataView(local.buffer);
    l.setUint32(0, 0x04034b50, true);
    l.setUint16(8, 8, true);
    l.setUint16(26, name.length, true);
    local.set(ascii(name), 30);
    const central = new Uint8Array(46 + name.length);
    const c = new DataView(central.buffer);
    c.setUint32(0, 0x02014b50, true);
    c.setUint16(10, 8, true);
    c.setUint32(20, packed.length, true);
    c.setUint16(28, name.length, true);
    c.setUint32(42, offset, true);
    central.set(ascii(name), 46);
    parts.push(local, packed);
    directory.push(central);
    offset += local.length + packed.length;
  }
  const end = new Uint8Array(22);
  const e = new DataView(end.buffer);
  e.setUint32(0, 0x06054b50, true);
  e.setUint16(10, entries.length, true);
  e.setUint32(16, offset, true);
  return join([...parts, ...directory, end]);
}
