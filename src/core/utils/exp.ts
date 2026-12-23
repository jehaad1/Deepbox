/**
 * Exponential of values that are not positive, for sums over Gaussian kernels.
 *
 * @internal
 * @see {@link https://deepbox.dev/docs/core-utils | Utilities, serialization & parallelism}
 */

/** 2^(j/64) / 2 for j in [0, 64). */
const ROOTS = Float64Array.from({ length: 64 }, (_, j) => 2 ** (j / 64) / 2);
/** 2^(i-1074) for i in [0, 1075], from the smallest number to 2. */
const POWERS = Float64Array.from({ length: 1076 }, (_, i) => 2 ** (i - 1074));

const INV_STEP = 64 / Math.LN2;
/** ln(2) / 64 as a sum of two numbers. Multiples of the first one are exact. */
const STEP_HI = 0.010830424695086549;
const STEP_LO = 1.162596423439437e-12;

/**
 * `exp(x)` for `x <= 0`, within 2 ULP and faster than `Math.exp`. NaN gives NaN, and
 * the result for a positive `x` is undefined.
 *
 * @internal
 */
export function expNonPositive(x: number): number {
  // exp(x) rounds to 0.
  if (x < -745.1332191019412) return 0;
  // x = k * ln(2) / 64 + r, with k the nearest integer.
  const k = (x * INV_STEP - 0.5) | 0;
  const r = x - k * STEP_HI - k * STEP_LO;
  const p = r + r * r * (0.5 + r * (1 / 6 + r * (1 / 24 + r * (1 / 120))));
  const root = ROOTS[k & 63] as number;
  return (root + root * p) * (POWERS[(k >> 6) + 1075] as number);
}
