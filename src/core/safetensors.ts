/**
 * Zero-dependency Hugging Face Safetensors binary codec.
 *
 * Implements the Safetensors wire format: an 8-byte little-endian unsigned
 * 64-bit header length, followed by a UTF-8 JSON header (padded with trailing
 * spaces to an 8-byte boundary), followed by tightly packed little-endian
 * tensor payloads.
 *
 * @see {@link https://deepbox.dev/docs/core-utils | Utilities, serialization & parallelism}
 */

import { DataValidationError, DTypeError, InvalidParameterError, ShapeError } from "./errors/index";
import type { DType, TypedArray } from "./types/index";
import {
  bfloat16BitsToFloat64,
  float16BitsToFloat64,
  float64ToBFloat16Bits,
  float64ToFloat16Bits,
} from "./utils/float16_bits";
import { dtypeToTypedArrayCtor, shapeToSize } from "./utils/index";

/** Default maximum header size in bytes (100 MB, matching Hugging Face safetensors). */
export const DEFAULT_SAFETENSORS_MAX_HEADER_SIZE = 100_000_000;

/** Deepbox dtypes supported by Safetensors serialization. */
export type SafetensorsSupportedDType =
  | "float64"
  | "float32"
  | "float16"
  | "bfloat16"
  | "int64"
  | "int32"
  | "uint8"
  | "bool";

/** Wire dtype identifiers supported by Deepbox Safetensors serialization. */
export type SafetensorsDType = "F64" | "F32" | "F16" | "BF16" | "I64" | "I32" | "U8" | "BOOL";

/** Parsed metadata for one tensor entry in a Safetensors header. */
export type SafetensorsTensorInfo = {
  readonly dtype: SafetensorsSupportedDType;
  readonly safetensorsDType: SafetensorsDType;
  readonly shape: readonly number[];
  readonly dataOffsets: readonly [number, number];
};

/** Parsed Safetensors header containing tensor descriptors and optional metadata. */
export type SafetensorsHeader = {
  readonly tensors: Record<string, SafetensorsTensorInfo>;
  readonly metadata: Record<string, string>;
};

/** Raw tensor record accepted by {@link encodeSafetensors}. */
export type SafetensorsTensorRecord = {
  readonly dtype: DType;
  readonly shape: readonly number[];
  readonly data: TypedArray;
};

/** Decoded tensor record returned by {@link decodeSafetensors}. */
export type SafetensorsDecodedTensorRecord = {
  readonly dtype: SafetensorsSupportedDType;
  readonly shape: readonly number[];
  readonly data: TypedArray;
};

/** Options controlling Safetensors header parsing and safety bounds. */
export type SafetensorsDecodeOptions = {
  /** Maximum permitted header size in bytes (default: 100_000_000). */
  readonly maxHeaderSize?: number;
};

/** Decoded Safetensors payload containing tensor records and file-level metadata. */
export type SafetensorsDecodeResult = {
  readonly tensors: Record<string, SafetensorsDecodedTensorRecord>;
  readonly metadata: Record<string, string>;
};

const FORBIDDEN_KEYS = new Set(["__proto__", "constructor", "prototype"]);

/** Other valid Safetensors dtypes that Deepbox cannot represent natively yet. */
const UNSUPPORTED_SAFETENSORS_DTYPES = new Set([
  "I8",
  "I16",
  "U16",
  "U32",
  "U64",
  "F8_E4M3",
  "F8_E5M2",
  "C64",
]);

type DTypeCodecMeta = {
  readonly deepbox: SafetensorsSupportedDType;
  readonly safetensors: SafetensorsDType;
  readonly wireBytes: number;
};

const DTYPE_TO_SAFETENSORS: Partial<Record<DType, DTypeCodecMeta>> = {
  float64: { deepbox: "float64", safetensors: "F64", wireBytes: 8 },
  float32: { deepbox: "float32", safetensors: "F32", wireBytes: 4 },
  float16: { deepbox: "float16", safetensors: "F16", wireBytes: 2 },
  bfloat16: { deepbox: "bfloat16", safetensors: "BF16", wireBytes: 2 },
  int64: { deepbox: "int64", safetensors: "I64", wireBytes: 8 },
  int32: { deepbox: "int32", safetensors: "I32", wireBytes: 4 },
  uint8: { deepbox: "uint8", safetensors: "U8", wireBytes: 1 },
  bool: { deepbox: "bool", safetensors: "BOOL", wireBytes: 1 },
};

const SAFETENSORS_TO_DTYPE: Record<SafetensorsDType, DTypeCodecMeta> = {
  F64: { deepbox: "float64", safetensors: "F64", wireBytes: 8 },
  F32: { deepbox: "float32", safetensors: "F32", wireBytes: 4 },
  F16: { deepbox: "float16", safetensors: "F16", wireBytes: 2 },
  BF16: { deepbox: "bfloat16", safetensors: "BF16", wireBytes: 2 },
  I64: { deepbox: "int64", safetensors: "I64", wireBytes: 8 },
  I32: { deepbox: "int32", safetensors: "I32", wireBytes: 4 },
  U8: { deepbox: "uint8", safetensors: "U8", wireBytes: 1 },
  BOOL: { deepbox: "bool", safetensors: "BOOL", wireBytes: 1 },
};

const IS_LITTLE_ENDIAN = (() => {
  const buf = new ArrayBuffer(2);
  new DataView(buf).setUint16(0, 0x0102, true);
  return new Uint8Array(buf)[0] === 0x02;
})();

const UTF8_ENCODER = new TextEncoder();
const UTF8_DECODER = new TextDecoder("utf-8", { fatal: true });

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function assertSafeKey(key: string, context: string): void {
  if (FORBIDDEN_KEYS.has(key)) {
    throw new DataValidationError(`Invalid safetensors ${context}: forbidden key '${key}'`);
  }
}

function toUint8Array(input: Uint8Array | ArrayBuffer): Uint8Array {
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  throw new InvalidParameterError(
    "bytes must be a Uint8Array or ArrayBuffer",
    "bytes",
    typeof input
  );
}

function resolveMaxHeaderSize(options?: SafetensorsDecodeOptions): number {
  const maxHeaderSize = options?.maxHeaderSize ?? DEFAULT_SAFETENSORS_MAX_HEADER_SIZE;
  if (
    typeof maxHeaderSize !== "number" ||
    !Number.isSafeInteger(maxHeaderSize) ||
    maxHeaderSize <= 0
  ) {
    throw new InvalidParameterError(
      `maxHeaderSize must be a positive safe integer; received ${String(maxHeaderSize)}`,
      "maxHeaderSize",
      maxHeaderSize
    );
  }
  return maxHeaderSize;
}

function copyLittleEndianBytes(src: Uint8Array, dst: Uint8Array, elemBytes: number): void {
  dst.set(src);
  if (!IS_LITTLE_ENDIAN && elemBytes > 1) {
    for (let base = 0; base < dst.length; base += elemBytes) {
      for (let lo = 0, hi = elemBytes - 1; lo < hi; lo++, hi--) {
        const tmp = dst[base + lo] ?? 0;
        dst[base + lo] = dst[base + hi] ?? 0;
        dst[base + hi] = tmp;
      }
    }
  }
}

function safeShapeSize(shape: readonly number[], context: string): number {
  let size = 1;
  for (const dim of shape) {
    if (typeof dim !== "number" || !Number.isSafeInteger(dim) || dim < 0) {
      throw new ShapeError(`${context} contains invalid dimension ${String(dim)}`);
    }
    if (dim === 0) {
      size = 0;
    } else if (size !== 0) {
      if (size > Math.floor(Number.MAX_SAFE_INTEGER / dim)) {
        throw new ShapeError(`${context} element count exceeds MAX_SAFE_INTEGER`);
      }
      size *= dim;
    }
  }
  return size;
}

function resolveEncodeMeta(dtype: DType): DTypeCodecMeta {
  const meta = DTYPE_TO_SAFETENSORS[dtype];
  if (!meta) {
    throw new DTypeError(
      `Safetensors serialization does not support dtype '${dtype}'. ` +
        "Supported dtypes: float64, float32, float16, bfloat16, int64, int32, uint8, bool."
    );
  }
  return meta;
}

function resolveDecodeMeta(rawDtype: string): DTypeCodecMeta {
  if (Object.hasOwn(SAFETENSORS_TO_DTYPE, rawDtype)) {
    return SAFETENSORS_TO_DTYPE[rawDtype as SafetensorsDType];
  }
  if (UNSUPPORTED_SAFETENSORS_DTYPES.has(rawDtype)) {
    throw new DTypeError(
      `Safetensors dtype '${rawDtype}' is not supported by Deepbox yet. ` +
        "Supported Safetensors dtypes: F64, F32, F16, BF16, I64, I32, U8, BOOL."
    );
  }
  throw new DataValidationError(`Unknown safetensors dtype '${rawDtype}'`);
}

function validateTypedArrayMatchesDType(data: TypedArray, dtype: DType, name: string): void {
  const expectedCtor = dtypeToTypedArrayCtor(dtype);
  if (!(data instanceof expectedCtor)) {
    throw new DTypeError(
      `Tensor '${name}' with dtype '${dtype}' requires ${expectedCtor.name}, received ${data.constructor.name}`
    );
  }
}

function parseHeaderInternal(
  bytes: Uint8Array,
  options?: SafetensorsDecodeOptions
): {
  readonly header: SafetensorsHeader;
  readonly dataOffset: number;
  readonly metas: Map<string, DTypeCodecMeta>;
} {
  const maxHeaderSize = resolveMaxHeaderSize(options);
  if (bytes.byteLength < 8) {
    throw new DataValidationError(
      `Invalid safetensors payload: expected at least 8 header length bytes, received ${bytes.byteLength}`
    );
  }

  const headerLenView = new DataView(bytes.buffer, bytes.byteOffset, 8);
  const headerLenBig = headerLenView.getBigUint64(0, true);
  if (headerLenBig === 0n) {
    throw new DataValidationError("Invalid safetensors payload: header length must be > 0");
  }
  const availableAfterLen = BigInt(bytes.byteLength - 8);
  if (headerLenBig > BigInt(maxHeaderSize)) {
    throw new DataValidationError(
      `Invalid safetensors payload: header length ${headerLenBig.toString()} exceeds maxHeaderSize ${maxHeaderSize}`
    );
  }
  if (headerLenBig > availableAfterLen) {
    throw new DataValidationError(
      `Invalid safetensors payload: header length ${headerLenBig.toString()} exceeds remaining payload size ${availableAfterLen.toString()}`
    );
  }

  const headerLen = Number(headerLenBig);
  const headerSlice = bytes.subarray(8, 8 + headerLen);
  let headerText: string;
  try {
    headerText = UTF8_DECODER.decode(headerSlice);
  } catch (err) {
    throw new DataValidationError(
      `Invalid safetensors header: malformed UTF-8 (${err instanceof Error ? err.message : String(err)})`,
      { cause: err }
    );
  }

  let parsedRaw: unknown;
  try {
    parsedRaw = JSON.parse(headerText);
  } catch (err) {
    throw new DataValidationError(
      `Invalid safetensors header: malformed JSON (${err instanceof Error ? err.message : String(err)})`,
      { cause: err }
    );
  }

  if (!isPlainObject(parsedRaw)) {
    throw new DataValidationError("Invalid safetensors header: top-level JSON must be an object");
  }

  const dataOffset = 8 + headerLen;
  const dataSectionLength = bytes.byteLength - dataOffset;
  const metadata: Record<string, string> = Object.create(null) as Record<string, string>;
  const tensors: Record<string, SafetensorsTensorInfo> = Object.create(null) as Record<
    string,
    SafetensorsTensorInfo
  >;
  const metas = new Map<string, DTypeCodecMeta>();
  const intervals: Array<{ name: string; start: number; end: number }> = [];

  for (const key of Object.keys(parsedRaw)) {
    assertSafeKey(key, "header");
    const entry = parsedRaw[key];

    if (key === "__metadata__") {
      if (!isPlainObject(entry)) {
        throw new DataValidationError(
          "Invalid safetensors header: '__metadata__' must be a string-valued object"
        );
      }
      for (const metaKey of Object.keys(entry)) {
        assertSafeKey(metaKey, "__metadata__");
        const metaVal = entry[metaKey];
        if (typeof metaVal !== "string") {
          throw new DataValidationError(
            `Invalid safetensors __metadata__['${metaKey}']: expected string, received ${typeof metaVal}`
          );
        }
        metadata[metaKey] = metaVal;
      }
      continue;
    }

    if (!isPlainObject(entry)) {
      throw new DataValidationError(
        `Invalid safetensors header entry '${key}': expected descriptor object`
      );
    }

    const rawDtype = entry["dtype"];
    if (typeof rawDtype !== "string") {
      throw new DataValidationError(`Invalid safetensors entry '${key}': dtype must be a string`);
    }
    const meta = resolveDecodeMeta(rawDtype);

    const rawShape = entry["shape"];
    if (!Array.isArray(rawShape)) {
      throw new DataValidationError(`Invalid safetensors entry '${key}': shape must be an array`);
    }
    const shape: number[] = [];
    for (const dim of rawShape) {
      if (typeof dim !== "number" || !Number.isSafeInteger(dim) || dim < 0) {
        throw new DataValidationError(
          `Invalid safetensors entry '${key}': shape contains invalid dimension ${String(dim)}`
        );
      }
      shape.push(dim);
    }
    const numElements = safeShapeSize(shape, `safetensors entry '${key}' shape`);

    const rawOffsets = entry["data_offsets"];
    if (!Array.isArray(rawOffsets) || rawOffsets.length !== 2) {
      throw new DataValidationError(
        `Invalid safetensors entry '${key}': data_offsets must be a [start, end] pair`
      );
    }
    const start = rawOffsets[0];
    const end = rawOffsets[1];
    if (
      typeof start !== "number" ||
      typeof end !== "number" ||
      !Number.isSafeInteger(start) ||
      !Number.isSafeInteger(end) ||
      start < 0 ||
      end < start ||
      end > dataSectionLength
    ) {
      throw new DataValidationError(
        `Invalid safetensors entry '${key}': data_offsets [${String(start)}, ${String(end)}] out of bounds for data length ${dataSectionLength}`
      );
    }

    const expectedByteLen = numElements * meta.wireBytes;
    if (!Number.isSafeInteger(expectedByteLen) || end - start !== expectedByteLen) {
      throw new DataValidationError(
        `Invalid safetensors entry '${key}': byte span ${end - start} does not match expected ${expectedByteLen} for shape [${shape.join(", ")}] and dtype ${meta.safetensors}`
      );
    }

    tensors[key] = {
      dtype: meta.deepbox,
      safetensorsDType: meta.safetensors,
      shape,
      dataOffsets: [start, end],
    };
    metas.set(key, meta);
    intervals.push({ name: key, start, end });
  }

  intervals.sort((a, b) => a.start - b.start || a.end - b.end);
  let cursor = 0;
  for (const interval of intervals) {
    if (interval.start !== cursor) {
      const relation = interval.start < cursor ? "overlaps previous tensor" : "leaves a gap";
      throw new DataValidationError(
        `Invalid safetensors payload: tensor '${interval.name}' at offset ${interval.start} ${relation} (expected ${cursor})`
      );
    }
    cursor = interval.end;
  }
  if (cursor !== dataSectionLength) {
    throw new DataValidationError(
      `Invalid safetensors payload: data section has ${dataSectionLength - cursor} trailing unreferenced byte(s)`
    );
  }

  return {
    header: {
      tensors: Object.assign({}, tensors),
      metadata: Object.assign({}, metadata),
    },
    dataOffset,
    metas,
  };
}

/**
 * Parse and validate only the Safetensors header without decoding tensor payloads.
 *
 * @param bytes - Raw Safetensors bytes
 * @param options - Optional header safety limits
 * @returns Parsed header descriptors and byte offset where tensor data begins
 * @throws {InvalidParameterError} If `bytes` or `options.maxHeaderSize` is invalid
 * @throws {DataValidationError} If the header is truncated, malformed, or fails validation
 * @throws {DTypeError} If a tensor uses a recognized-but-unsupported Safetensors dtype
 *
 * @example
 * ```ts
 * import { encodeSafetensors, readSafetensorsHeader } from 'deepbox/core';
 *
 * const bytes = encodeSafetensors({
 *   weight: { dtype: 'float32', shape: [2], data: new Float32Array([1, 2]) },
 * });
 * const { header, dataOffset } = readSafetensorsHeader(bytes);
 * console.log(header.tensors['weight']?.shape, dataOffset); // [2]
 * ```
 */
export function readSafetensorsHeader(
  bytes: Uint8Array | ArrayBuffer,
  options?: SafetensorsDecodeOptions
): { readonly header: SafetensorsHeader; readonly dataOffset: number } {
  const view = toUint8Array(bytes);
  const { header, dataOffset } = parseHeaderInternal(view, options);
  return { header, dataOffset };
}

/**
 * Encode a map of typed arrays into the binary Safetensors format.
 *
 * Tensor names are written in deterministic lexicographical order, the UTF-8
 * JSON header is space-padded to an 8-byte boundary, and payloads are tightly
 * packed in little-endian byte order.
 *
 * @param tensors - Map of tensor name to `{ dtype, shape, data }`
 * @param metadata - Optional string-to-string file metadata stored under `__metadata__`
 * @returns Encoded Safetensors binary buffer
 * @throws {InvalidParameterError} If `tensors` or `metadata` is not a plain object
 * @throws {DataValidationError} If any key is forbidden (`__proto__`, `constructor`, `prototype`, `__metadata__`)
 * @throws {DTypeError} If a tensor dtype is unsupported or its TypedArray mismatches its dtype
 * @throws {ShapeError} If a tensor shape is invalid or its data length does not match its shape
 *
 * @example
 * ```ts
 * import { decodeSafetensors, encodeSafetensors } from 'deepbox/core';
 *
 * const bytes = encodeSafetensors(
 *   { bias: { dtype: 'float32', shape: [2], data: new Float32Array([0.5, -0.5]) } },
 *   { format: 'pt' }
 * );
 * const decoded = decodeSafetensors(bytes);
 * console.log(decoded.metadata['format']); // 'pt'
 * ```
 */
export function encodeSafetensors(
  tensors: Record<string, SafetensorsTensorRecord>,
  metadata?: Record<string, string>
): Uint8Array {
  if (!isPlainObject(tensors)) {
    throw new InvalidParameterError("tensors must be a plain object", "tensors", typeof tensors);
  }

  const names = Object.keys(tensors).sort();
  const headerEntries: Record<
    string,
    {
      dtype: SafetensorsDType;
      shape: readonly number[];
      data_offsets: [number, number];
    }
  > = {};

  const prepared: Array<{
    readonly name: string;
    readonly record: SafetensorsTensorRecord;
    readonly meta: DTypeCodecMeta;
    readonly size: number;
    readonly byteStart: number;
    readonly byteEnd: number;
  }> = [];

  let totalDataBytes = 0;
  for (const name of names) {
    assertSafeKey(name, "tensors");
    if (name === "__metadata__") {
      throw new DataValidationError(
        "Invalid safetensors tensor name '__metadata__': reserved for file metadata"
      );
    }
    const record = tensors[name];
    if (!isPlainObject(record)) {
      throw new InvalidParameterError(
        `Tensor entry '${name}' must be an object with dtype, shape, and data`,
        `tensors.${name}`,
        record
      );
    }
    const meta = resolveEncodeMeta(record.dtype);
    if (!Array.isArray(record.shape)) {
      throw new ShapeError(`Tensor '${name}' shape must be an array`);
    }
    const size = safeShapeSize(record.shape, `Tensor '${name}' shape`);
    validateTypedArrayMatchesDType(record.data, record.dtype, name);
    if (record.data.length !== size) {
      throw new ShapeError(
        `Tensor '${name}' data length ${record.data.length} does not match shape [${record.shape.join(", ")}] (expected ${size})`
      );
    }

    const byteLen = size * meta.wireBytes;
    if (!Number.isSafeInteger(totalDataBytes + byteLen)) {
      throw new ShapeError("Total safetensors payload size exceeds MAX_SAFE_INTEGER");
    }
    const byteStart = totalDataBytes;
    const byteEnd = totalDataBytes + byteLen;
    totalDataBytes = byteEnd;

    headerEntries[name] = {
      dtype: meta.safetensors,
      shape: [...record.shape],
      data_offsets: [byteStart, byteEnd],
    };
    prepared.push({ name, record, meta, size, byteStart, byteEnd });
  }

  const headerPayload: Record<string, unknown> = { ...headerEntries };
  if (metadata !== undefined) {
    if (!isPlainObject(metadata)) {
      throw new InvalidParameterError(
        "metadata must be a plain string-valued object",
        "metadata",
        typeof metadata
      );
    }
    const metaKeys = Object.keys(metadata).sort();
    if (metaKeys.length > 0) {
      const cleanMeta: Record<string, string> = {};
      for (const mk of metaKeys) {
        assertSafeKey(mk, "metadata");
        const mv = metadata[mk];
        if (typeof mv !== "string") {
          throw new InvalidParameterError(
            `metadata['${mk}'] must be a string; received ${typeof mv}`,
            `metadata.${mk}`,
            mv
          );
        }
        cleanMeta[mk] = mv;
      }
      headerPayload["__metadata__"] = cleanMeta;
    }
  }

  const headerBytes = UTF8_ENCODER.encode(JSON.stringify(headerPayload));
  // Pad header with trailing ASCII spaces (0x20) so 8 + headerLen stays 8-byte aligned.
  const paddingLen = (8 - (headerBytes.byteLength % 8)) % 8;
  const paddedHeaderLen = headerBytes.byteLength + paddingLen;

  const output = new Uint8Array(8 + paddedHeaderLen + totalDataBytes);
  const lenView = new DataView(output.buffer, output.byteOffset, 8);
  lenView.setBigUint64(0, BigInt(paddedHeaderLen), true);
  output.set(headerBytes, 8);
  if (paddingLen > 0) {
    output.fill(0x20, 8 + headerBytes.byteLength, 8 + paddedHeaderLen);
  }

  const dataBase = 8 + paddedHeaderLen;
  const outDataView = new DataView(output.buffer, output.byteOffset + dataBase, totalDataBytes);

  for (const item of prepared) {
    const { record, meta, size, byteStart } = item;
    if (size === 0) continue;

    if (meta.deepbox === "float16") {
      const src = record.data as Float32Array;
      for (let i = 0; i < size; i++) {
        outDataView.setUint16(byteStart + i * 2, float64ToFloat16Bits(src[i] ?? 0), true);
      }
    } else if (meta.deepbox === "bfloat16") {
      const src = record.data as Float32Array;
      for (let i = 0; i < size; i++) {
        outDataView.setUint16(byteStart + i * 2, float64ToBFloat16Bits(src[i] ?? 0), true);
      }
    } else if (meta.deepbox === "bool") {
      const src = record.data as Uint8Array;
      for (let i = 0; i < size; i++) {
        output[dataBase + byteStart + i] = src[i] ? 1 : 0;
      }
    } else {
      const srcBytes = new Uint8Array(
        record.data.buffer,
        record.data.byteOffset,
        size * meta.wireBytes
      );
      copyLittleEndianBytes(
        srcBytes,
        output.subarray(dataBase + byteStart, dataBase + item.byteEnd),
        meta.wireBytes
      );
    }
  }

  return output;
}

/**
 * Decode a binary Safetensors payload into typed arrays and metadata.
 *
 * Validates header bounds, strict UTF-8/JSON, contiguous non-overlapping tensor
 * intervals, and boolean values before returning fresh aligned TypedArrays.
 *
 * @param bytes - Raw Safetensors bytes
 * @param options - Optional header safety limits
 * @returns Decoded tensors and metadata
 * @throws {InvalidParameterError} If `bytes` or `options.maxHeaderSize` is invalid
 * @throws {DataValidationError} If the payload fails Safetensors validation
 * @throws {DTypeError} If a tensor uses an unsupported Safetensors dtype
 *
 * @example
 * ```ts
 * import { decodeSafetensors, encodeSafetensors } from 'deepbox/core';
 *
 * const bytes = encodeSafetensors({
 *   ids: { dtype: 'int32', shape: [3], data: new Int32Array([1, 2, 3]) },
 * });
 * const { tensors } = decodeSafetensors(bytes);
 * console.log(Array.from(tensors['ids']!.data as Int32Array)); // [1, 2, 3]
 * ```
 */
export function decodeSafetensors(
  bytes: Uint8Array | ArrayBuffer,
  options?: SafetensorsDecodeOptions
): SafetensorsDecodeResult {
  const view = toUint8Array(bytes);
  const { header, dataOffset, metas } = parseHeaderInternal(view, options);
  const tensors: Record<string, SafetensorsDecodedTensorRecord> = {};
  const payloadView = new DataView(
    view.buffer,
    view.byteOffset + dataOffset,
    view.byteLength - dataOffset
  );

  for (const [name, info] of Object.entries(header.tensors)) {
    const meta = metas.get(name);
    if (!meta) continue;
    const [start, end] = info.dataOffsets;
    const numElements = shapeToSize(info.shape);
    const Ctor = dtypeToTypedArrayCtor(meta.deepbox);
    const typed = new Ctor(numElements);

    if (numElements > 0) {
      if (meta.deepbox === "float16") {
        const out = typed as Float32Array;
        for (let i = 0; i < numElements; i++) {
          out[i] = float16BitsToFloat64(payloadView.getUint16(start + i * 2, true));
        }
      } else if (meta.deepbox === "bfloat16") {
        const out = typed as Float32Array;
        for (let i = 0; i < numElements; i++) {
          out[i] = bfloat16BitsToFloat64(payloadView.getUint16(start + i * 2, true));
        }
      } else if (meta.deepbox === "bool") {
        const out = typed as Uint8Array;
        const src = view.subarray(dataOffset + start, dataOffset + end);
        for (let i = 0; i < numElements; i++) {
          const b = src[i] ?? 0;
          if (b !== 0 && b !== 1) {
            throw new DataValidationError(
              `Invalid safetensors BOOL element at tensor '${name}'[${i}]: expected 0 or 1, received ${b}`
            );
          }
          out[i] = b;
        }
      } else {
        const dstBytes = new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
        copyLittleEndianBytes(
          view.subarray(dataOffset + start, dataOffset + end),
          dstBytes,
          meta.wireBytes
        );
      }
    }

    tensors[name] = {
      dtype: meta.deepbox,
      shape: info.shape,
      data: typed,
    };
  }

  return {
    tensors,
    metadata: header.metadata,
  };
}
