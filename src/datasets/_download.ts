/**
 * Internal download helpers shared by the remote dataset loaders: timeout and cancellation
 * signals, a bounded body reader and an optional SHA-256 integrity check.
 *
 * @module datasets/_download
 * @internal
 * @see {@link https://deepbox.dev/docs/datasets-builtin | Deepbox documentation}
 */

import { DataValidationError, DeepboxError, InvalidParameterError } from "../core/errors";
import {
  buildFetchSignal,
  DEFAULT_ARCHIVE_MAX_BYTES,
  readResponseBytes,
} from "../core/utils/fetch";

export {
  buildFetchSignal,
  DEFAULT_ARCHIVE_TIMEOUT_MS,
  DEFAULT_MAX_DECOMPRESSED_BYTES,
  DEFAULT_TEXT_MAX_BYTES,
  DEFAULT_TIMEOUT_MS,
  readResponseBytes,
  validateDownloadLimits,
} from "../core/utils/fetch";

const SHA256_HEX = /^[0-9a-f]{64}$/i;

/** Validate an optional SHA-256 checksum option (64 hexadecimal characters). */
export function validateChecksum(name: string, value: unknown): void {
  if (value !== undefined && (typeof value !== "string" || !SHA256_HEX.test(value))) {
    throw new InvalidParameterError(
      `${name} must be a SHA-256 digest of 64 hexadecimal characters`,
      name,
      value
    );
  }
}

/**
 * Compare the SHA-256 digest of `bytes` with `expected` (hexadecimal, any case).
 *
 * @throws {DeepboxError} If `globalThis.crypto.subtle` is unavailable.
 * @throws {DataValidationError} If the digests differ.
 */
export async function verifySha256(
  bytes: Uint8Array,
  expected: string,
  label: string
): Promise<void> {
  const subtle = globalThis.crypto?.subtle;
  if (subtle === undefined) {
    throw new DeepboxError(
      `Cannot verify the checksum of ${label}: globalThis.crypto.subtle is not available in this runtime.`
    );
  }
  const digest = new Uint8Array(await subtle.digest("SHA-256", bytes as Uint8Array<ArrayBuffer>));
  let actual = "";
  for (const byte of digest) actual += byte.toString(16).padStart(2, "0");
  if (actual !== expected.toLowerCase()) {
    throw new DataValidationError(
      `SHA-256 checksum mismatch for ${label}: expected ${expected.toLowerCase()}, received ${actual}.`
    );
  }
}

/**
 * Download `url` into memory with a timeout, a size cap and an optional SHA-256 check.
 *
 * Errors that are not {@link DeepboxError}s and not a timeout or an abort are rethrown as they
 * are, so the caller can add its own context.
 *
 * @param url - Address to fetch
 * @param label - Name of the download used in timeout, abort and checksum messages
 * @param options - Limits, signal and expected digest
 * @param httpError - Builds the message for a non-2xx response
 * @throws {DeepboxError} If the response is not ok, times out, is aborted or exceeds `maxBytes`
 * @throws {DataValidationError} If `checksum` is given and does not match
 */
export async function downloadBytes(
  url: string,
  label: string,
  options: {
    readonly timeout?: number | undefined;
    readonly defaultTimeout: number;
    readonly maxBytes?: number | undefined;
    readonly checksum?: string | undefined;
    readonly abortSignal?: AbortSignal | undefined;
  },
  httpError: (status: number, statusText: string) => string
): Promise<Uint8Array> {
  const maxBytes = options.maxBytes ?? DEFAULT_ARCHIVE_MAX_BYTES;
  const { signal, cleanup } = buildFetchSignal({
    timeout: options.timeout,
    abortSignal: options.abortSignal,
    defaultTimeout: options.defaultTimeout,
  });
  let bytes: Uint8Array;
  try {
    const response = await fetch(url, signal ? { signal } : {});
    if (!response.ok) throw new DeepboxError(httpError(response.status, response.statusText));
    bytes = await readResponseBytes(response, maxBytes);
  } catch (err) {
    if (err instanceof DOMException && err.name === "TimeoutError") {
      throw new DeepboxError(`Timed out fetching ${label}. Increase timeout or check network.`);
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new DeepboxError(`Fetch aborted for ${label}`);
    }
    throw err;
  } finally {
    cleanup();
  }
  if (options.checksum !== undefined) await verifySha256(bytes, options.checksum, label);
  return bytes;
}
