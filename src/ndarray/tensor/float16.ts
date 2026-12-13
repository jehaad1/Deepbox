/**
 * Software Float16 (IEEE 754 half-precision) and BFloat16 typed arrays.
 *
 * JavaScript has no native Float16Array, so these classes wrap a Uint16Array
 * for storage and convert to/from float64 on access. This provides memory
 * efficiency (2 bytes per element) while maintaining correct IEEE 754
 * half-precision semantics.
 *
 * @module ndarray/tensor/float16
 * @see {@link https://deepbox.dev/docs/ndarray-tensor | Deepbox documentation}
 */

import { IndexError, InvalidParameterError } from "../../core/errors/index";
import {
  bfloat16BitsToFloat64,
  float16BitsToFloat64,
  float64ToBFloat16Bits,
  float64ToFloat16Bits,
  roundToBFloat16,
  roundToFloat16,
} from "../../core/utils/float16_bits";

/**
 * Resolve a TypedArray-style relative bound: truncated, negative values count
 * from the end, and the result is clamped to `[0, length]`.
 */
function resolveBound(value: number, length: number): number {
  const v = Math.trunc(value);
  if (Number.isNaN(v)) return 0;
  return v < 0 ? Math.max(0, length + v) : Math.min(v, length);
}

// ─── Float16Array ───────────────────────────────────────────────────────────────

/**
 * Software IEEE 754 half-precision floating-point array.
 *
 * Stores elements in 2 bytes each (Uint16Array backing) and converts
 * to/from float64 on access. Provides the same interface as native
 * TypedArrays so they can be used with Deepbox tensors.
 *
 * @example
 * ```ts
 * import { Float16Array } from 'deepbox/ndarray';
 *
 * const arr = Float16Array.from([1.5, 2.5, 3.5]);
 * console.log(arr[0]); // 1.5 (after float16 rounding)
 * console.log(arr.length); // 3
 * console.log(arr.BYTES_PER_ELEMENT); // 2
 * ```
 */
export class Float16Array {
  /** Bytes per element (always 2). */
  static readonly BYTES_PER_ELEMENT = 2;

  /** Numeric index access (implemented via a Proxy in the constructor). */
  [index: number]: number;
  /** Underlying uint16 storage. */
  readonly _storage: Uint16Array;
  /** Number of elements. */
  readonly length: number;
  /** Bytes per element (always 2). */
  readonly BYTES_PER_ELEMENT = 2;
  /** ArrayBuffer backing the storage. */
  readonly buffer: ArrayBuffer;
  /** Byte offset into the buffer. */
  readonly byteOffset: number;
  /** Byte length of the storage. */
  readonly byteLength: number;

  /**
   * @param lengthOrData - Element count, an array-like of numbers (each is
   *   rounded to float16), or an `ArrayBuffer` holding raw 16-bit patterns.
   * @param byteOffset - Byte offset into the buffer (buffer form only).
   * @param length - Element count to view (buffer form only).
   * @throws {InvalidParameterError} If a numeric length is not a non-negative integer.
   */
  constructor(
    lengthOrData: number | ArrayLike<number> | ArrayBuffer,
    byteOffset?: number,
    length?: number
  ) {
    if (typeof lengthOrData === "number") {
      if (!Number.isInteger(lengthOrData) || lengthOrData < 0) {
        throw new InvalidParameterError(
          `Float16Array length must be a non-negative integer; received ${String(lengthOrData)}`,
          "length",
          lengthOrData
        );
      }
      this._storage = new Uint16Array(lengthOrData);
      this.length = lengthOrData;
    } else if (lengthOrData instanceof ArrayBuffer) {
      this._storage = new Uint16Array(lengthOrData, byteOffset, length);
      this.length = this._storage.length;
    } else {
      this._storage = new Uint16Array(lengthOrData.length);
      this.length = lengthOrData.length;
      for (let i = 0; i < lengthOrData.length; i++) {
        this._storage[i] = float64ToFloat16Bits(Number(lengthOrData[i]));
      }
    }
    this.buffer = this._storage.buffer as ArrayBuffer;
    this.byteOffset = this._storage.byteOffset;
    this.byteLength = this._storage.byteLength;

    // biome-ignore lint/correctness/noConstructorReturn: Proxy is required for indexed element access with automatic float16 conversion
    return new Proxy(this, {
      get(target, prop, receiver) {
        if (typeof prop === "string" && /^\d+$/.test(prop)) {
          const idx = Number(prop);
          if (idx >= 0 && idx < target.length) {
            return float16BitsToFloat64(target._storage[idx]!);
          }
          return undefined;
        }
        return Reflect.get(target, prop, receiver);
      },
      set(target, prop, value) {
        if (typeof prop === "string" && /^\d+$/.test(prop)) {
          const idx = Number(prop);
          if (idx >= 0 && idx < target.length) {
            target._storage[idx] = float64ToFloat16Bits(Number(value));
            return true;
          }
          return true;
        }
        return Reflect.set(target, prop, value);
      },
    });
  }

  /**
   * Create a Float16Array from an iterable of numbers.
   */
  static from(source: ArrayLike<number> | Iterable<number>): Float16Array {
    const arr = Array.isArray(source) ? source : Array.from(source as Iterable<number>);
    return new Float16Array(arr);
  }

  /**
   * Create a Float16Array with the given values.
   */
  static of(...values: number[]): Float16Array {
    return new Float16Array(values);
  }

  /**
   * Get the element at `index` (negative counts from the end), or
   * `undefined` when out of range.
   */
  at(index: number): number | undefined {
    const i = Math.trunc(index) || 0;
    const idx = i < 0 ? this.length + i : i;
    if (!(idx >= 0 && idx < this.length)) return undefined;
    return float16BitsToFloat64(this._storage[idx]!);
  }

  /**
   * Copy numbers from `source` into this array starting at `offset`, rounding
   * each to float16.
   *
   * @throws {IndexError} If the values do not fit starting at `offset`
   *   (same condition as `TypedArray.prototype.set`).
   */
  set(source: ArrayLike<number>, offset = 0): void {
    if (!Number.isInteger(offset) || offset < 0 || offset + source.length > this.length) {
      throw new IndexError(
        `cannot set ${source.length} values at offset ${String(offset)} in an array of length ${this.length}`,
        { index: offset, validRange: [0, this.length] }
      );
    }
    for (let i = 0; i < source.length; i++) {
      this._storage[offset + i] = float64ToFloat16Bits(Number(source[i]));
    }
  }

  /**
   * Create a copy of a portion of the array.
   */
  slice(start = 0, end = this.length): Float16Array {
    const s = resolveBound(start, this.length);
    const e = resolveBound(end, this.length);
    const result = new Float16Array(Math.max(0, e - s));
    result._storage.set(this._storage.subarray(s, Math.max(s, e)));
    return result;
  }

  /**
   * Create a view over a portion of the array that shares memory with it.
   */
  subarray(begin = 0, end = this.length): Float16Array {
    const sub = this._storage.subarray(begin, end);
    return new Float16Array(sub.buffer as ArrayBuffer, sub.byteOffset, sub.length);
  }

  /**
   * Fill the range `[start, end)` with a value rounded to float16.
   */
  fill(value: number, start = 0, end = this.length): this {
    const bits = float64ToFloat16Bits(value);
    this._storage.fill(bits, start, end);
    return this;
  }

  /**
   * Copy elements within the array.
   */
  copyWithin(target: number, start: number, end?: number): this {
    this._storage.copyWithin(target, start, end);
    return this;
  }

  /** Iterator over the element values. */
  *[Symbol.iterator](): IterableIterator<number> {
    for (let i = 0; i < this.length; i++) {
      yield float16BitsToFloat64(this._storage[i]!);
    }
  }

  /** String tag. */
  get [Symbol.toStringTag](): string {
    return "Float16Array";
  }

  /** Convert to a regular Array. */
  toArray(): number[] {
    const result: number[] = [];
    for (let i = 0; i < this.length; i++) {
      result.push(float16BitsToFloat64(this._storage[i]!));
    }
    return result;
  }
}

// ─── BFloat16Array ───────────────────────────────────────────────────────────────

/**
 * Software BFloat16 (Brain Floating Point) array.
 *
 * BFloat16 uses the same exponent range as float32 (8 bits) but only
 * 7 mantissa bits, making it ideal for deep learning workloads where
 * dynamic range matters more than precision.
 *
 * @example
 * ```ts
 * import { BFloat16Array } from 'deepbox/ndarray';
 *
 * const arr = BFloat16Array.from([1.0, 2.0, 3.0]);
 * console.log(arr[0]); // 1.0
 * console.log(arr.BYTES_PER_ELEMENT); // 2
 * ```
 */
export class BFloat16Array {
  /** Bytes per element (always 2). */
  static readonly BYTES_PER_ELEMENT = 2;

  /** Numeric index access (implemented via a Proxy in the constructor). */
  [index: number]: number;
  /** Underlying uint16 storage. */
  readonly _storage: Uint16Array;
  /** Number of elements. */
  readonly length: number;
  /** Bytes per element (always 2). */
  readonly BYTES_PER_ELEMENT = 2;
  /** ArrayBuffer backing the storage. */
  readonly buffer: ArrayBuffer;
  /** Byte offset into the buffer. */
  readonly byteOffset: number;
  /** Byte length of the storage. */
  readonly byteLength: number;

  /**
   * @param lengthOrData - Element count, an array-like of numbers (each is
   *   rounded to bfloat16), or an `ArrayBuffer` holding raw 16-bit patterns.
   * @param byteOffset - Byte offset into the buffer (buffer form only).
   * @param length - Element count to view (buffer form only).
   * @throws {InvalidParameterError} If a numeric length is not a non-negative integer.
   */
  constructor(
    lengthOrData: number | ArrayLike<number> | ArrayBuffer,
    byteOffset?: number,
    length?: number
  ) {
    if (typeof lengthOrData === "number") {
      if (!Number.isInteger(lengthOrData) || lengthOrData < 0) {
        throw new InvalidParameterError(
          `BFloat16Array length must be a non-negative integer; received ${String(lengthOrData)}`,
          "length",
          lengthOrData
        );
      }
      this._storage = new Uint16Array(lengthOrData);
      this.length = lengthOrData;
    } else if (lengthOrData instanceof ArrayBuffer) {
      this._storage = new Uint16Array(lengthOrData, byteOffset, length);
      this.length = this._storage.length;
    } else {
      this._storage = new Uint16Array(lengthOrData.length);
      this.length = lengthOrData.length;
      for (let i = 0; i < lengthOrData.length; i++) {
        this._storage[i] = float64ToBFloat16Bits(Number(lengthOrData[i]));
      }
    }
    this.buffer = this._storage.buffer as ArrayBuffer;
    this.byteOffset = this._storage.byteOffset;
    this.byteLength = this._storage.byteLength;

    // biome-ignore lint/correctness/noConstructorReturn: Proxy is required for indexed element access with automatic bfloat16 conversion
    return new Proxy(this, {
      get(target, prop, receiver) {
        if (typeof prop === "string" && /^\d+$/.test(prop)) {
          const idx = Number(prop);
          if (idx >= 0 && idx < target.length) {
            return bfloat16BitsToFloat64(target._storage[idx]!);
          }
          return undefined;
        }
        return Reflect.get(target, prop, receiver);
      },
      set(target, prop, value) {
        if (typeof prop === "string" && /^\d+$/.test(prop)) {
          const idx = Number(prop);
          if (idx >= 0 && idx < target.length) {
            target._storage[idx] = float64ToBFloat16Bits(Number(value));
            return true;
          }
          return true;
        }
        return Reflect.set(target, prop, value);
      },
    });
  }

  /**
   * Create a BFloat16Array from an iterable of numbers.
   */
  static from(source: ArrayLike<number> | Iterable<number>): BFloat16Array {
    const arr = Array.isArray(source) ? source : Array.from(source as Iterable<number>);
    return new BFloat16Array(arr);
  }

  /**
   * Create a BFloat16Array with the given values.
   */
  static of(...values: number[]): BFloat16Array {
    return new BFloat16Array(values);
  }

  /**
   * Get the element at `index` (negative counts from the end), or
   * `undefined` when out of range.
   */
  at(index: number): number | undefined {
    const i = Math.trunc(index) || 0;
    const idx = i < 0 ? this.length + i : i;
    if (!(idx >= 0 && idx < this.length)) return undefined;
    return bfloat16BitsToFloat64(this._storage[idx]!);
  }

  /**
   * Copy numbers from `source` into this array starting at `offset`, rounding
   * each to bfloat16.
   *
   * @throws {IndexError} If the values do not fit starting at `offset`
   *   (same condition as `TypedArray.prototype.set`).
   */
  set(source: ArrayLike<number>, offset = 0): void {
    if (!Number.isInteger(offset) || offset < 0 || offset + source.length > this.length) {
      throw new IndexError(
        `cannot set ${source.length} values at offset ${String(offset)} in an array of length ${this.length}`,
        { index: offset, validRange: [0, this.length] }
      );
    }
    for (let i = 0; i < source.length; i++) {
      this._storage[offset + i] = float64ToBFloat16Bits(Number(source[i]));
    }
  }

  /**
   * Create a copy of a portion of the array.
   */
  slice(start = 0, end = this.length): BFloat16Array {
    const s = resolveBound(start, this.length);
    const e = resolveBound(end, this.length);
    const result = new BFloat16Array(Math.max(0, e - s));
    result._storage.set(this._storage.subarray(s, Math.max(s, e)));
    return result;
  }

  /**
   * Create a view over a portion of the array that shares memory with it.
   */
  subarray(begin = 0, end = this.length): BFloat16Array {
    const sub = this._storage.subarray(begin, end);
    return new BFloat16Array(sub.buffer as ArrayBuffer, sub.byteOffset, sub.length);
  }

  /**
   * Fill the range `[start, end)` with a value rounded to bfloat16.
   */
  fill(value: number, start = 0, end = this.length): this {
    const bits = float64ToBFloat16Bits(value);
    this._storage.fill(bits, start, end);
    return this;
  }

  /**
   * Copy elements within the array.
   */
  copyWithin(target: number, start: number, end?: number): this {
    this._storage.copyWithin(target, start, end);
    return this;
  }

  /** Iterator over the element values. */
  *[Symbol.iterator](): IterableIterator<number> {
    for (let i = 0; i < this.length; i++) {
      yield bfloat16BitsToFloat64(this._storage[i]!);
    }
  }

  /** String tag. */
  get [Symbol.toStringTag](): string {
    return "BFloat16Array";
  }

  /** Convert to a regular Array. */
  toArray(): number[] {
    const result: number[] = [];
    for (let i = 0; i < this.length; i++) {
      result.push(bfloat16BitsToFloat64(this._storage[i]!));
    }
    return result;
  }
}

// ─── Conversion Utilities ────────────────────────────────────────────────────

/**
 * Convert float16 bits to float64, and the reverse (`float64ToFloat16Bits`).
 * The bfloat16 pair works the same way. Useful for serialization.
 * `roundToFloat16` / `roundToBFloat16` snap a number onto the half-precision grid.
 */
export {
  bfloat16BitsToFloat64,
  float16BitsToFloat64,
  float64ToBFloat16Bits,
  float64ToFloat16Bits,
  roundToBFloat16,
  roundToFloat16,
};
