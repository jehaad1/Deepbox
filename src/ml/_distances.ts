/**
 * Squared distances and dot products of one vector with every row of a matrix.
 *
 * Four rows at a time, because a single sum waits for the latency of its additions. Every sum is
 * taken in the order of the features, so results have the same bits as one row at a time.
 *
 * @module ml
 * @internal
 * @see {@link https://deepbox.dev/docs/ml-overview | Machine learning}
 */

/**
 * `out[i] = |q - row i|²` for the vector of `d` elements at `q[at]` and `n` rows of `rows`. With
 * `used`, only the first `used` elements count.
 */
export function squaredDistances(
  q: Float64Array,
  at: number,
  rows: Float64Array,
  n: number,
  d: number,
  out: Float64Array,
  used = d
): void {
  let i = 0;
  for (; i + 3 < n; i += 4) {
    const p0 = i * d;
    const p1 = p0 + d;
    const p2 = p1 + d;
    const p3 = p2 + d;
    let s0 = 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    for (let k = 0; k < used; k++) {
      const v = q[at + k] as number;
      const d0 = v - (rows[p0 + k] as number);
      const d1 = v - (rows[p1 + k] as number);
      const d2 = v - (rows[p2 + k] as number);
      const d3 = v - (rows[p3 + k] as number);
      s0 += d0 * d0;
      s1 += d1 * d1;
      s2 += d2 * d2;
      s3 += d3 * d3;
    }
    out[i] = s0;
    out[i + 1] = s1;
    out[i + 2] = s2;
    out[i + 3] = s3;
  }
  for (; i < n; i++) {
    let s = 0;
    for (let k = 0, p = i * d; k < used; k++) {
      const diff = (q[at + k] as number) - (rows[p + k] as number);
      s += diff * diff;
    }
    out[i] = s;
  }
}

/** `out[i] = q · row i`, with the same arguments as {@link squaredDistances}. */
export function rowProducts(
  q: Float64Array,
  at: number,
  rows: Float64Array,
  n: number,
  d: number,
  out: Float64Array
): void {
  let i = 0;
  for (; i + 3 < n; i += 4) {
    const p0 = i * d;
    const p1 = p0 + d;
    const p2 = p1 + d;
    const p3 = p2 + d;
    let s0 = 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    for (let k = 0; k < d; k++) {
      const v = q[at + k] as number;
      s0 += v * (rows[p0 + k] as number);
      s1 += v * (rows[p1 + k] as number);
      s2 += v * (rows[p2 + k] as number);
      s3 += v * (rows[p3 + k] as number);
    }
    out[i] = s0;
    out[i + 1] = s1;
    out[i + 2] = s2;
    out[i + 3] = s3;
  }
  for (; i < n; i++) {
    let s = 0;
    for (let k = 0, p = i * d; k < d; k++) s += (q[at + k] as number) * (rows[p + k] as number);
    out[i] = s;
  }
}
