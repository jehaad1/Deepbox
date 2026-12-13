/**
 * Tensor-level Safetensors serialization and atomic file I/O.
 *
 * @see {@link https://deepbox.dev/docs/ndarray-tensor | Deepbox documentation}
 */

import {
  DeepboxError,
  DeviceError,
  DTypeError,
  decodeSafetensors,
  dtypeToTypedArrayCtor,
  encodeSafetensors,
  InvalidParameterError,
  type SafetensorsDecodeOptions,
  type SafetensorsTensorRecord,
  type TypedArray,
} from "../core";
import { isDenseLayout, offsetFromFlatIndex } from "./tensor/strides";
import { computeStrides, Tensor } from "./tensor/Tensor";

/** Decoded Safetensors bundle containing Deepbox CPU tensors and file metadata. */
export type SafetensorsLoadResult = {
  readonly tensors: Record<string, Tensor>;
  readonly metadata: Record<string, string>;
};

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function materializeContiguousTypedArray(t: Tensor): TypedArray {
  if (t.isDeviceTensor) {
    throw new DeviceError(
      `Cannot serialize tensor on device '${t.device}' to safetensors synchronously; ` +
        "move it to CPU first with `await tensor.cpu()`."
    );
  }
  if (t.dtype === "string" || t.dtype === "complex64" || t.dtype === "complex128") {
    throw new DTypeError(
      `Safetensors serialization does not support dtype '${t.dtype}'. ` +
        "Supported dtypes: float64, float32, float16, bfloat16, int64, int32, uint8, bool."
    );
  }

  const data = t.data as TypedArray;
  if (isDenseLayout(t.shape, t.strides)) {
    if (t.offset === 0 && data.length === t.size) {
      return data;
    }
    return data.subarray(t.offset, t.offset + t.size);
  }

  const Ctor = dtypeToTypedArrayCtor(t.dtype);
  const out = new Ctor(t.size);
  const logicalStrides = computeStrides(t.shape);
  if (out instanceof BigInt64Array && data instanceof BigInt64Array) {
    for (let i = 0; i < t.size; i++) {
      out[i] = data[offsetFromFlatIndex(i, logicalStrides, t.strides, t.offset)] ?? 0n;
    }
    return out;
  }
  const numSrc = data as Exclude<TypedArray, BigInt64Array>;
  const numOut = out as Exclude<TypedArray, BigInt64Array>;
  for (let i = 0; i < t.size; i++) {
    numOut[i] = numSrc[offsetFromFlatIndex(i, logicalStrides, t.strides, t.offset)] ?? 0;
  }
  return out;
}

/**
 * Serialize a map of Deepbox tensors into the binary Safetensors format.
 *
 * Non-contiguous or offset views are materialized in row-major order. Contiguous
 * CPU tensors are encoded without an intermediate copy.
 *
 * @param tensors - Record mapping tensor names to {@link Tensor} instances
 * @param metadata - Optional string-to-string metadata stored under `__metadata__`
 * @returns Encoded Safetensors binary buffer
 * @throws {InvalidParameterError} If `tensors` is not a plain object or contains non-Tensor values
 * @throws {DeviceError} If any tensor lives on a non-host device such as `webgpu`
 * @throws {DTypeError} If any tensor uses an unsupported dtype (such as `string`)
 *
 * @example
 * ```ts
 * import { fromSafetensors, tensor, toSafetensors } from 'deepbox/ndarray';
 *
 * const bytes = toSafetensors({ w: tensor([[1, 2], [3, 4]]) }, { model: 'demo' });
 * const loaded = fromSafetensors(bytes);
 * console.log(loaded.tensors['w']?.shape, loaded.metadata['model']); // [2, 2] 'demo'
 * ```
 */
export function toSafetensors(
  tensors: Record<string, Tensor>,
  metadata?: Record<string, string>
): Uint8Array {
  if (!isPlainRecord(tensors)) {
    throw new InvalidParameterError("tensors must be a plain object", "tensors", typeof tensors);
  }
  const records: Record<string, SafetensorsTensorRecord> = {};
  for (const name of Object.keys(tensors)) {
    if (name === "__proto__" || name === "constructor" || name === "prototype") {
      throw new InvalidParameterError(`Forbidden tensor name '${name}'`, "tensors", name);
    }
    const tensor = tensors[name];
    if (!(tensor instanceof Tensor)) {
      throw new InvalidParameterError(
        `tensors['${name}'] must be a Tensor instance`,
        `tensors.${name}`,
        tensor
      );
    }
    records[name] = {
      dtype: tensor.dtype,
      shape: tensor.shape,
      data: materializeContiguousTypedArray(tensor),
    };
  }
  return encodeSafetensors(records, metadata);
}

/**
 * Deserialize a binary Safetensors buffer into Deepbox CPU tensors.
 *
 * @param bytes - Raw Safetensors bytes
 * @param options - Optional header validation limits
 * @returns Object containing `tensors` (CPU {@link Tensor} map) and `metadata`
 * @throws {InvalidParameterError} If `bytes` or `options.maxHeaderSize` is invalid
 * @throws {DataValidationError} If the buffer fails Safetensors validation
 * @throws {DTypeError} If a tensor uses an unsupported Safetensors dtype
 *
 * @example
 * ```ts
 * import { fromSafetensors, tensor, toSafetensors } from 'deepbox/ndarray';
 *
 * const bytes = toSafetensors({ bias: tensor([0.25, -0.25]) });
 * const { tensors } = fromSafetensors(bytes);
 * console.log(tensors['bias']?.toArray()); // [0.25, -0.25]
 * ```
 */
export function fromSafetensors(
  bytes: Uint8Array | ArrayBuffer,
  options?: SafetensorsDecodeOptions
): SafetensorsLoadResult {
  const decoded = decodeSafetensors(bytes, options);
  const tensors: Record<string, Tensor> = {};
  for (const [name, record] of Object.entries(decoded.tensors)) {
    tensors[name] = Tensor.fromTypedArray({
      data: record.data,
      shape: record.shape,
      dtype: record.dtype,
      device: "cpu",
    });
  }
  return {
    tensors,
    metadata: decoded.metadata,
  };
}

type FsLike = {
  promises: {
    writeFile(path: string, data: Uint8Array): Promise<void>;
    rename(oldPath: string, newPath: string): Promise<void>;
    rm(path: string, options: { force: boolean }): Promise<void>;
    readFile(path: string): Promise<Uint8Array>;
  };
};

async function importNodeFs(): Promise<FsLike> {
  try {
    const mod = await import("node:fs");
    return mod as unknown as FsLike;
  } catch {
    throw new DeepboxError(
      "File I/O is only available in Node.js. Use toSafetensors()/fromSafetensors() in browsers."
    );
  }
}

/**
 * Save a map of Deepbox tensors to a `.safetensors` file atomically (Node.js only).
 *
 * Writes to a sibling temporary file and renames it into place so a failed write
 * never leaves a truncated target file.
 *
 * @param path - Destination file path
 * @param tensors - Record mapping tensor names to {@link Tensor} instances
 * @param metadata - Optional string-to-string metadata stored under `__metadata__`
 * @throws {InvalidParameterError} If `path` is empty or `tensors` is invalid
 * @throws {DeviceError} If any tensor resides on a non-host device such as `webgpu`
 * @throws {DTypeError} If any tensor has an unsupported dtype
 * @throws {DeepboxError} If writing fails or `node:fs` is unavailable
 *
 * @example
 * ```ts
 * import { rmSync } from 'node:fs';
 * import { tmpdir } from 'node:os';
 * import { join } from 'node:path';
 * import { loadSafetensors, saveSafetensors, tensor } from 'deepbox/ndarray';
 *
 * const file = join(tmpdir(), `deepbox-st-${process.pid}.safetensors`);
 * await saveSafetensors(file, { w: tensor([1, 2, 3]) });
 * const loaded = await loadSafetensors(file);
 * rmSync(file, { force: true });
 * console.log(loaded.tensors['w']?.toArray()); // [1, 2, 3]
 * ```
 */
export async function saveSafetensors(
  path: string,
  tensors: Record<string, Tensor>,
  metadata?: Record<string, string>
): Promise<void> {
  if (typeof path !== "string" || path.length === 0) {
    throw new InvalidParameterError("path must be a non-empty string", "path", path);
  }
  const bytes = toSafetensors(tensors, metadata);
  try {
    const fs = await importNodeFs();
    const temporary = `${path}.${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}.tmp`;
    try {
      await fs.promises.writeFile(temporary, bytes);
      await fs.promises.rename(temporary, path);
    } catch (err) {
      await fs.promises.rm(temporary, { force: true }).catch(() => undefined);
      throw err;
    }
  } catch (err) {
    if (err instanceof DeepboxError) throw err;
    throw new DeepboxError(
      `Failed to save safetensors to '${path}': ${err instanceof Error ? err.message : String(err)}`,
      { cause: err }
    );
  }
}

/**
 * Load tensors and metadata from a `.safetensors` file (Node.js only).
 *
 * @param path - Source file path
 * @param options - Optional header validation limits
 * @returns Object containing `tensors` (CPU {@link Tensor} map) and `metadata`
 * @throws {InvalidParameterError} If `path` is empty or `options.maxHeaderSize` is invalid
 * @throws {DataValidationError} If the file fails Safetensors validation
 * @throws {DTypeError} If a tensor uses an unsupported Safetensors dtype
 * @throws {DeepboxError} If reading fails or `node:fs` is unavailable
 *
 * @example
 * ```ts
 * import { rmSync } from 'node:fs';
 * import { tmpdir } from 'node:os';
 * import { join } from 'node:path';
 * import { loadSafetensors, saveSafetensors, tensor } from 'deepbox/ndarray';
 *
 * const file = join(tmpdir(), `deepbox-st-load-${process.pid}.safetensors`);
 * await saveSafetensors(file, { b: tensor([4, 5]) });
 * const { tensors } = await loadSafetensors(file);
 * rmSync(file, { force: true });
 * console.log(tensors['b']?.toArray()); // [4, 5]
 * ```
 */
export async function loadSafetensors(
  path: string,
  options?: SafetensorsDecodeOptions
): Promise<SafetensorsLoadResult> {
  if (typeof path !== "string" || path.length === 0) {
    throw new InvalidParameterError("path must be a non-empty string", "path", path);
  }
  try {
    const fs = await importNodeFs();
    const bytes = await fs.promises.readFile(path);
    return fromSafetensors(bytes, options);
  } catch (err) {
    if (err instanceof DeepboxError) throw err;
    throw new DeepboxError(
      `Failed to load safetensors from '${path}': ${err instanceof Error ? err.message : String(err)}`,
      { cause: err }
    );
  }
}
