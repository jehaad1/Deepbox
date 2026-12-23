import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { DataValidationError, DeepboxError, InvalidParameterError } from "../../src/core";
import { DataFrame } from "../../src/dataframe";
import { fetchIMDB } from "../../src/datasets";

// Every fetch is mocked: no test here touches the network.

// Node.js 22 and 24 load their fetch code on first use, and that code reads `process.versions`,
// which `inBrowser` hides. Load it before that.
beforeAll(async () => {
  await new Response("a").text();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

const ascii = (text: string): Uint8Array => new TextEncoder().encode(text);

/** Run `fn` as in a browser, where there is no Node.js file system. */
async function inBrowser<T>(fetchFn: typeof fetch, fn: () => Promise<T>): Promise<T> {
  vi.stubGlobal("fetch", fetchFn);
  const versions = Object.getOwnPropertyDescriptor(process, "versions") as PropertyDescriptor;
  Object.defineProperty(process, "versions", { ...versions, value: {} });
  try {
    return await fn();
  } finally {
    Object.defineProperty(process, "versions", versions);
  }
}

/** A response that streams `chunk` until the reader stops it. */
function endless(chunk: string): { response: Response; sent: () => number } {
  let sent = 0;
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      sent += chunk.length;
      controller.enqueue(ascii(chunk));
      if (sent > 50_000_000) controller.error(new Error("the reader never stopped"));
    },
  });
  return { response: new Response(body), sent: () => sent };
}

/** A fetch that never answers and only ends when its signal aborts. */
const stalled = ((_url: string, init?: RequestInit) =>
  new Promise<Response>((_resolve, reject) => {
    init?.signal?.addEventListener("abort", () => reject(init.signal?.reason));
  })) as typeof fetch;

const withDeadline = <T>(promise: Promise<T>): Promise<T | "still waiting"> =>
  Promise.race([
    promise,
    new Promise<"still waiting">((resolve) => setTimeout(() => resolve("still waiting"), 3000)),
  ]);

describe("DataFrame.readCsv and readJson over fetch", () => {
  const json = new DataFrame({ a: [1, 2] }).toJsonString();

  it("reads a response within the limits", async () => {
    await inBrowser(
      async () => new Response("\ufeffa,b\n1,é\n"),
      async () => {
        const df = await DataFrame.readCsv("https://m.test/a.csv", { maxBytes: 100 });
        expect(df.columns).toEqual(["a", "b"]);
        expect(df.toArray()).toEqual([[1, "é"]]);
      }
    );
    await inBrowser(
      async () => new Response(json),
      async () => {
        const df = await DataFrame.readJson("https://m.test/a.json", { timeout: 0 });
        expect(df.toArray()).toEqual([[1], [2]]);
      }
    );
  });

  it("stops reading at maxBytes", async () => {
    for (const read of [
      () => DataFrame.readCsv("https://m.test/a.csv", { maxBytes: 100_000 }),
      () => DataFrame.readJson("https://m.test/a.json", { maxBytes: 100_000 }),
    ]) {
      const body = endless("1,2,3\n".repeat(1000));
      await inBrowser(
        async () => body.response,
        async () => {
          await expect(read()).rejects.toThrow(DataValidationError);
        }
      );
      expect(body.sent()).toBeLessThan(200_000);
    }
  });

  it("rejects a declared length above the default limit of 1 GB", async () => {
    const huge = async () => new Response(json, { headers: { "content-length": String(2 ** 31) } });
    await inBrowser(huge, async () => {
      await expect(DataFrame.readCsv("https://m.test/a.csv")).rejects.toThrow(/maxBytes/);
      await expect(DataFrame.readJson("https://m.test/a.json")).rejects.toThrow(/maxBytes/);
      const raised = await DataFrame.readJson("https://m.test/a.json", { maxBytes: 2 ** 32 });
      expect(raised.toArray()).toEqual([[1], [2]]);
    });
  });

  it("stops waiting after timeout", async () => {
    await inBrowser(stalled, async () => {
      for (const read of [DataFrame.readCsv, DataFrame.readJson]) {
        const result = withDeadline(read("https://m.test/a", { timeout: 20 }));
        await expect(result).rejects.toThrow(/timed out/);
      }
    });
  });

  it("keeps the messages for a failed response", async () => {
    await inBrowser(
      async () => new Response("", { status: 404, statusText: "Not Found" }),
      async () => {
        await expect(DataFrame.readCsv("https://m.test/a")).rejects.toThrow(
          "Failed to fetch CSV: HTTP 404: Not Found"
        );
        await expect(DataFrame.readJson("https://m.test/a")).rejects.toThrow(
          "Failed to fetch JSON: HTTP 404: Not Found"
        );
      }
    );
  });

  it("validates the limits", async () => {
    for (const bad of [{ maxBytes: 0 }, { maxBytes: 1.5 }, { timeout: -1 }]) {
      await expect(DataFrame.readCsv("a.csv", bad)).rejects.toThrow(InvalidParameterError);
      await expect(DataFrame.readJson("a.json", bad)).rejects.toThrow(InvalidParameterError);
    }
  });
});

describe("text dataset JSON mirror", () => {
  const mirror = JSON.stringify({ data: ["good", "bad"], target: [1, 0] });

  it("rejects a response above 1 GB", async () => {
    vi.stubGlobal(
      "fetch",
      async () => new Response(mirror, { headers: { "content-length": String(2 ** 31) } })
    );
    await expect(fetchIMDB({ baseUrl: "https://m.test" })).rejects.toThrow(DeepboxError);
    await expect(fetchIMDB({ baseUrl: "https://m.test" })).rejects.toThrow(/exceeds maxBytes/);
    const raised = await fetchIMDB({ baseUrl: "https://m.test", maxBytes: 2 ** 32 });
    expect(raised.texts).toEqual(["good", "bad"]);
  });

  it("does not apply a smaller maxBytes, which is documented for the archive", async () => {
    vi.stubGlobal("fetch", async () => new Response(mirror));
    const imdb = await fetchIMDB({ baseUrl: "https://m.test", maxBytes: 5 });
    expect(imdb.texts).toEqual(["good", "bad"]);
  });
});
