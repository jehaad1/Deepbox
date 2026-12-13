/**
 * Pure IEEE 754 binary16 (float16) and bfloat16 bit-level conversion helpers.
 *
 * @see {@link https://deepbox.dev/docs/core-utils | Utilities, serialization & parallelism}
 */

const FLOAT16_EXPONENT_BIAS = 15;
const FLOAT16_MANTISSA_BITS = 10;

const float32View = new Float32Array(1);
const int32View = new Int32Array(float32View.buffer);

/** Round to nearest integer, ties to even (IEEE 754 default rounding). */
function roundTiesToEven(x: number): number {
  const fl = Math.floor(x);
  const diff = x - fl;
  if (diff > 0.5) return fl + 1;
  if (diff < 0.5) return fl;
  return fl % 2 === 0 ? fl : fl + 1;
}

/**
 * Convert a JavaScript number (float64) to IEEE 754 half-precision (uint16).
 *
 * Handles NaN, +/-Infinity, -0, denormalized numbers, round-to-nearest-even,
 * overflow to Infinity, and underflow to zero.
 */
export function float64ToFloat16Bits(value: number): number {
  if (Number.isNaN(value)) return 0x7e00;
  if (value === 0) return Object.is(value, -0) ? 0x8000 : 0;
  if (!Number.isFinite(value)) return value > 0 ? 0x7c00 : 0xfc00;

  // Convert directly from float64 so intermediate float32 rounding never double-rounds.
  const sign = value < 0 ? 0x8000 : 0;
  const abs = Math.abs(value);

  // 65520 is the midpoint between max half (65504) and 2^16; values >= 65520 overflow to Infinity.
  if (abs >= 65520) return sign | 0x7c00;

  if (abs < 2 ** -14) {
    const m = roundTiesToEven(abs * 2 ** 24);
    return sign | m;
  }

  let e = Math.floor(Math.log2(abs));
  if (abs / 2 ** e < 1) e--;
  else if (abs / 2 ** e >= 2) e++;
  let m = roundTiesToEven((abs / 2 ** e - 1) * 1024);
  if (m === 1024) {
    m = 0;
    e++;
    if (e > 15) return sign | 0x7c00;
  }
  return sign | ((e + FLOAT16_EXPONENT_BIAS) << FLOAT16_MANTISSA_BITS) | m;
}

/**
 * Convert IEEE 754 half-precision (uint16) to a JavaScript number (float64).
 */
export function float16BitsToFloat64(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1;
  const exponent = (bits >>> FLOAT16_MANTISSA_BITS) & 0x1f;
  const mantissa = bits & 0x03ff;

  if (exponent === 0x1f) {
    return mantissa === 0 ? sign * Infinity : Number.NaN;
  }
  if (exponent === 0) {
    return sign * 2 ** -14 * (mantissa / 1024);
  }
  return sign * 2 ** (exponent - FLOAT16_EXPONENT_BIAS) * (1 + mantissa / 1024);
}

/**
 * Convert a JavaScript number to bfloat16 bits (rounded float32 upper 16 bits).
 */
export function float64ToBFloat16Bits(value: number): number {
  if (Number.isNaN(value)) return 0x7fc0;
  float32View[0] = value;
  const f32bits = int32View[0] ?? 0;
  const roundingBias = ((f32bits >> 16) & 1) + 0x7fff;
  return (f32bits + roundingBias) >>> 16;
}

/**
 * Convert bfloat16 bits to a JavaScript number.
 */
export function bfloat16BitsToFloat64(bits: number): number {
  int32View[0] = bits << 16;
  return float32View[0] ?? 0;
}

/**
 * Round a number to the nearest representable IEEE 754 binary16 value
 * (ties to even, overflow to +/-Infinity).
 */
export function roundToFloat16(value: number): number {
  return float16BitsToFloat64(float64ToFloat16Bits(value));
}

/** Round a number to the nearest representable bfloat16 value (ties to even). */
export function roundToBFloat16(value: number): number {
  return bfloat16BitsToFloat64(float64ToBFloat16Bits(value));
}
