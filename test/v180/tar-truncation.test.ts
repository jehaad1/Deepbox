import { gzipSync } from "node:zlib";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DataValidationError } from "../../src/core";
import { fetchCIFAR10, fetchIMDB } from "../../src/datasets";
import { extractTarFiles } from "../../src/datasets/_archive";

// Every fetch is mocked: no test here touches the network.

afterEach(() => {
  vi.unstubAllGlobals();
});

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

/** One tar entry; `size` is the raw size field and defaults to the octal length of `text`. */
function tarEntry(name: string, text: string, size?: string | Uint8Array, type = "0"): Uint8Array {
  const header = new Uint8Array(512);
  header.set(ascii(name), 0);
  const field = size ?? `${text.length.toString(8).padStart(11, "0")}\0`;
  header.set(typeof field === "string" ? ascii(field) : field, 124);
  header.set(ascii(type), 156);
  const body = new Uint8Array(Math.ceil(text.length / 512) * 512);
  body.set(ascii(text));
  return join([header, body]);
}

const tarText = (tar: Uint8Array): [string, string][] =>
  extractTarFiles(tar).map((f) => [f.name, new TextDecoder().decode(f.data)]);

describe("tar reader", () => {
  const good = tarEntry("a.txt", "first");

  it("rejects an entry that is longer than the archive", () => {
    const tar = join([good, tarEntry("b.txt", "cut", "00000010000\0")]);
    expect(() => extractTarFiles(tar)).toThrow(DataValidationError);
    expect(() => extractTarFiles(tar)).toThrow(/truncated: entry "b\.txt" needs 4096 bytes/);
    // The same for the block that holds a long name.
    expect(() =>
      extractTarFiles(join([tarEntry("././@LongLink", "x", "00000010000\0", "L"), good]))
    ).toThrow(/truncated/);
    // Data without its final padding is complete.
    expect(tarText(good.subarray(0, 512 + 5))).toEqual([["a.txt", "first"]]);
  });

  it("rejects an archive that ends inside a header", () => {
    expect(() => extractTarFiles(join([good, good.subarray(0, 200)]))).toThrow(
      /ends inside an entry header/
    );
    expect(tarText(join([good, new Uint8Array(200)]))).toEqual([["a.txt", "first"]]);
  });

  it("rejects an unreadable size instead of reading it as 0", () => {
    const negative = new Uint8Array(12).fill(0xff);
    for (const size of ["-1000\0", "12x4\0", "0x10\0", "1 1\0", negative]) {
      const tar = join([tarEntry("b.txt", "data", size), good]);
      expect(() => extractTarFiles(tar)).toThrow(DataValidationError);
      expect(() => extractTarFiles(tar)).toThrow(/"b\.txt" has an invalid size field/);
    }
  });

  it("reads blank, space-padded and base-256 sizes", () => {
    const base256 = new Uint8Array(12);
    base256[0] = 0x80;
    base256[11] = 4;
    for (const size of ["      4 \0", "4\0", "00000000004 ", base256]) {
      expect(tarText(join([tarEntry("b.txt", "data", size), good]))).toEqual([
        ["b.txt", "data"],
        ["a.txt", "first"],
      ]);
    }
    expect(tarText(join([tarEntry("dir/", "", "            ", "5"), good]))).toHaveLength(1);
  });

  it("ignores the size of links and folders, which have no data block", () => {
    expect(tarText(join([good, tarEntry("link", "", "00000010000\0", "2")]))).toHaveLength(1);
  });

  it("makes the archive loaders fail instead of returning part of the data", async () => {
    const imdb = join([
      tarEntry("aclImdb/train/neg/0_1.txt", "bad"),
      tarEntry("aclImdb/train/pos/0_9.txt", "cut", "00000010000\0"),
    ]);
    vi.stubGlobal("fetch", async () => new Response(gzipSync(imdb)));
    await expect(
      fetchIMDB({ archiveUrl: "https://m.test/a.tar.gz", subset: "train" })
    ).rejects.toThrow(/truncated: entry "aclImdb\/train\/pos\/0_9\.txt"/);
    await expect(fetchCIFAR10({ baseUrl: "https://m.test/" })).rejects.toThrow(/truncated/);
  });
});
