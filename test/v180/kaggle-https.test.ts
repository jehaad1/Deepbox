import { afterEach, describe, expect, it, vi } from "vitest";
import { InvalidParameterError } from "../../src/core";
import {
  fetchKaggleDataset,
  fetchKaggleDatasetInfo,
  listKaggleFiles,
  searchKaggleDatasets,
} from "../../src/datasets";

const credentials = { username: "user", key: "test-key" };

afterEach(() => {
  vi.unstubAllGlobals();
});

function stubFetch() {
  const fetchMock = vi.fn(async (_url: string) => new Response("[]"));
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

describe("Kaggle API key over http", () => {
  it.each([
    "http://mirror.example.com/api",
    "http://10.0.0.5/api",
    "http://localhost.example.com/api",
    "http://127.0.0.1.example.com/api",
    "http://localhost@example.com/api",
  ])("rejects %s before any request", async (apiBaseUrl) => {
    const fetchMock = stubFetch();
    const options = { credentials, apiBaseUrl };
    for (const call of [
      () => fetchKaggleDataset("owner/data", options),
      () => fetchKaggleDatasetInfo("owner/data", options),
      () => listKaggleFiles("owner/data", options),
      () => searchKaggleDatasets("data", options),
    ]) {
      await expect(call()).rejects.toThrow(InvalidParameterError);
    }
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it.each([
    "https://mirror.example.com/api",
    "http://localhost:8080/api",
    "http://127.0.0.1:8080/api",
    "http://[::1]:8080/api",
  ])("accepts %s", async (apiBaseUrl) => {
    const fetchMock = stubFetch();
    await expect(searchKaggleDatasets("data", { credentials, apiBaseUrl })).resolves.toEqual([]);
    expect(fetchMock).toHaveBeenCalledOnce();
    expect(fetchMock.mock.calls[0]?.[0]).toBe(`${apiBaseUrl}/datasets/list?search=data`);
  });
});
