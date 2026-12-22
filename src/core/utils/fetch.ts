/**
 * Internal helpers for `fetch`: timeout and cancellation signals and a bounded body reader. Shared
 * by the DataFrame readers and the dataset loaders, and not exported from any entry point.
 *
 * @internal
 * @see {@link https://deepbox.dev/docs/core-utils | Utilities, serialization & parallelism}
 */

import { DataValidationError, DeepboxError, InvalidParameterError } from "../errors/index";

/** Default fetch timeout for a small file, in milliseconds. */
export const DEFAULT_TIMEOUT_MS = 30_000;
/** Default fetch timeout for a large archive, in milliseconds. */
export const DEFAULT_ARCHIVE_TIMEOUT_MS = 600_000;
/** Default cap on the bytes downloaded for one archive (512 MB). */
export const DEFAULT_ARCHIVE_MAX_BYTES = 512 * 1024 * 1024;
/** Default cap on the bytes a gzip stream may expand to (1 GB). */
export const DEFAULT_MAX_DECOMPRESSED_BYTES = 1024 * 1024 * 1024;
/** Default cap on the bytes of one CSV or JSON response (1 GB). */
export const DEFAULT_TEXT_MAX_BYTES = 1024 * 1024 * 1024;
/** Largest delay (about 24.8 days) that timers accept without overflowing. */
const MAX_TIMEOUT_MS = 2_147_483_647;

/**
 * Build the signal passed to `fetch`: the caller's signal, a timeout, or both.
 * `cleanup` clears the timer and detaches the listener once the request is done.
 */
export function buildFetchSignal(opts: {
  readonly timeout?: number | undefined;
  readonly abortSignal?: AbortSignal | undefined;
  readonly defaultTimeout?: number | undefined;
}): {
  signal: AbortSignal | undefined;
  cleanup: () => void;
} {
  const ms =
    opts.timeout === undefined ? (opts.defaultTimeout ?? DEFAULT_TIMEOUT_MS) : opts.timeout;
  const userSignal = opts.abortSignal;
  if (ms <= 0) return { signal: userSignal, cleanup: () => {} };

  const controller = new AbortController();
  // Timers overflow above 2^31 - 1 ms and would fire immediately, so clamp the delay.
  const timer = setTimeout(
    () => controller.abort(new DOMException("Fetch timed out", "TimeoutError")),
    Math.min(ms, MAX_TIMEOUT_MS)
  );
  let onAbort: (() => void) | undefined;
  if (userSignal) {
    if (userSignal.aborted) {
      controller.abort(userSignal.reason);
    } else {
      onAbort = () => controller.abort(userSignal.reason);
      userSignal.addEventListener("abort", onAbort, { once: true });
    }
  }
  return {
    signal: controller.signal,
    cleanup: () => {
      // Clear the timer so it does not keep the event loop alive after a fast response.
      clearTimeout(timer);
      if (userSignal && onAbort) userSignal.removeEventListener("abort", onAbort);
    },
  };
}

/**
 * Read a response body into one array, rejecting it as soon as it is known to exceed `maxBytes`
 * (from the `content-length` header or from the bytes streamed so far).
 */
export async function readResponseBytes(response: Response, maxBytes: number): Promise<Uint8Array> {
  const contentLength = response.headers.get("content-length");
  if (contentLength !== null) {
    const parsed = Number(contentLength);
    if (Number.isFinite(parsed) && parsed > maxBytes) {
      throw new DeepboxError(
        `Response content-length ${parsed} exceeds maxBytes limit ${maxBytes}. ` +
          "Increase maxBytes or use a smaller dataset."
      );
    }
  }

  if (!response.body) {
    const buffer = await response.arrayBuffer();
    if (buffer.byteLength > maxBytes) {
      throw new DeepboxError(
        `Response body ${buffer.byteLength} bytes exceeds maxBytes limit ${maxBytes}.`
      );
    }
    return new Uint8Array(buffer);
  }

  const reader = response.body.getReader();
  let totalBytes = 0;
  const chunks: Uint8Array[] = [];

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        totalBytes += value.byteLength;
        if (totalBytes > maxBytes) {
          await reader.cancel().catch(() => undefined);
          throw new DeepboxError(
            `Response body exceeds maxBytes limit ${maxBytes}. Streamed ${totalBytes} bytes so far.`
          );
        }
        chunks.push(value);
      }
    }
  } finally {
    reader.releaseLock();
  }

  const out = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out;
}

/** Limits of one download. */
export type DownloadLimits = {
  readonly timeout?: number | undefined;
  readonly maxBytes?: number | undefined;
  readonly maxDecompressedBytes?: number | undefined;
};

/** Validate `timeout`, `maxBytes` and `maxDecompressedBytes` when they are given. */
export function validateDownloadLimits(options: DownloadLimits): void {
  if (
    options.timeout !== undefined &&
    !(Number.isFinite(options.timeout) && options.timeout >= 0)
  ) {
    throw new InvalidParameterError(
      "timeout must be a non-negative number of milliseconds",
      "timeout",
      options.timeout
    );
  }
  for (const name of ["maxBytes", "maxDecompressedBytes"] as const) {
    const value = options[name];
    if (value !== undefined && (!Number.isSafeInteger(value) || value <= 0)) {
      throw new InvalidParameterError(
        `${name} must be a positive safe integer; received ${String(value)}`,
        name,
        value
      );
    }
  }
}

/**
 * Fetch `url` and decode the body as UTF-8, with a timeout and a size cap.
 *
 * @throws {DataValidationError} If the response is not ok
 * @throws {DeepboxError} If the request times out or the body exceeds the cap
 */
export async function fetchText(
  url: string,
  options: { readonly timeout?: number | undefined; readonly maxBytes?: number | undefined }
): Promise<string> {
  const { signal, cleanup } = buildFetchSignal({
    timeout: options.timeout,
    defaultTimeout: DEFAULT_ARCHIVE_TIMEOUT_MS,
  });
  try {
    const response = await fetch(url, signal ? { signal } : {});
    if (!response.ok) {
      throw new DataValidationError(`HTTP ${response.status}: ${response.statusText}`);
    }
    const bytes = await readResponseBytes(response, options.maxBytes ?? DEFAULT_TEXT_MAX_BYTES);
    return new TextDecoder().decode(bytes);
  } catch (err) {
    if (err instanceof DOMException && err.name === "TimeoutError") {
      throw new DeepboxError("the request timed out; raise timeout, or set it to 0 for no limit");
    }
    throw err;
  } finally {
    cleanup();
  }
}
