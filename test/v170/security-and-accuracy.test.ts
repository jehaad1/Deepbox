import { describe, expect, it } from "vitest";
import { DataValidationError, fromJSON, InvalidParameterError, toJSON } from "../../src/core";
import { DataFrame } from "../../src/dataframe";
import { extractTarFiles } from "../../src/datasets/_archive";
import { fetchKaggleDataset, fetchKaggleDatasetInfo } from "../../src/datasets/kaggle";
import { GaussianKDE } from "../../src/stats";

describe("Security and accuracy hardening", () => {
  it("fromJSON rejects malformed or oversized __bigint tags and preserves non-tag objects", () => {
    expect(() =>
      fromJSON('{"__type":"Tensor","data":[{"__bigint":"abc"}],"shape":[1],"dtype":"int64"}')
    ).toThrow(DataValidationError);

    expect(() =>
      fromJSON(
        `{"__type":"Tensor","data":[{"__bigint":"${"9".repeat(2000)}"}],"shape":[1],"dtype":"int64"}`
      )
    ).toThrow(DataValidationError);

    // Non-tag objects that happen to have __number plus another key stay intact
    const payload = fromJSON(
      '{"__type":"Estimator","className":"Custom","params":{"x":{"__number":"NaN","extra":1}},"state":{}}'
    );
    expect(payload.__type).toBe("Estimator");
    if (payload.__type === "Estimator") {
      expect(payload.params["x"]).toEqual({ __number: "NaN", extra: 1 });
    }

    // Valid roundtrip for special numbers and bigints still works
    const roundtrip = fromJSON(
      toJSON({
        __type: "Tensor",
        data: [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, -0],
        shape: [4],
        dtype: "float64",
      })
    );
    if (roundtrip.__type === "Tensor") {
      expect(Number.isNaN(roundtrip.data[0])).toBe(true);
      expect(roundtrip.data[1]).toBe(Number.POSITIVE_INFINITY);
      expect(roundtrip.data[2]).toBe(Number.NEGATIVE_INFINITY);
      expect(Object.is(roundtrip.data[3], -0)).toBe(true);
    }
  });

  it("fromJSON rejects overflowing tensor shapes and __proto__ keys", () => {
    expect(() =>
      fromJSON('{"__type":"Tensor","data":[],"shape":[1000000000,1000000000],"dtype":"float64"}')
    ).toThrow(DataValidationError);

    expect(() =>
      fromJSON(
        '{"__type":"Estimator","className":"X","params":{"__proto__":{"polluted":true}},"state":{}}'
      )
    ).toThrow(DataValidationError);

    expect(() =>
      fromJSON(
        '{"__type":"ModuleState","parameters":{"__proto__":{"data":[1],"shape":[1],"dtype":"float32"}},"buffers":{}}'
      )
    ).toThrow(DataValidationError);
  });

  it("DataFrame.eval rejects deeply nested expressions without stack overflow", () => {
    const df = new DataFrame({ a: [1, 2, 3] });
    const deepParens = `${"(".repeat(300)}a${")".repeat(300)}`;
    expect(() => df.eval(deepParens)).toThrow(InvalidParameterError);

    const deepNot = `${"not ".repeat(300)}a`;
    expect(() => df.eval(deepNot)).toThrow(InvalidParameterError);
  });

  it("extractTarFiles does not hang on negative octal size headers", () => {
    const buf = new Uint8Array(1024);
    // Write a filename and a malicious negative size "-1000" (octal -512)
    buf.set(new TextEncoder().encode("evil.txt"), 0);
    buf.set(new TextEncoder().encode("-1000\0"), 124);
    buf[156] = 48; // '0' regular file
    // Since 1.8.0 an unreadable size is an error; before, the entry was dropped without notice.
    expect(() => extractTarFiles(buf)).toThrow(DataValidationError);
  });

  it("Kaggle fetch rejects path traversal filenames and non-HTTP apiBaseUrl", async () => {
    await expect(
      fetchKaggleDataset("owner/dataset", {
        credentials: { username: "u", key: "k" },
        file: "dir/../../etc/passwd",
      })
    ).rejects.toThrow(InvalidParameterError);

    await expect(
      fetchKaggleDatasetInfo("owner/dataset", {
        credentials: { username: "u", key: "k" },
        apiBaseUrl: "file:///etc/passwd",
      })
    ).rejects.toThrow(InvalidParameterError);
  });

  it("GaussianKDE constructor rejects NaN and infinite data directly", () => {
    expect(() => new GaussianKDE(new Float64Array([1, Number.NaN, 3]), 1.0)).toThrow(
      InvalidParameterError
    );
    expect(() => new GaussianKDE(new Float64Array([1, Number.POSITIVE_INFINITY]), 1.0)).toThrow(
      InvalidParameterError
    );
  });
});
