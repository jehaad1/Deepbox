import { test } from "vitest";

/** The defaults of Vitest 4. Vitest 5 runs at least 64 iterations, too many for the slow cases. */
const RUN = { time: 500, iterations: 10, warmupTime: 100, warmupIterations: 5 };

/** Register one benchmark. Vitest 5 offers `bench` only inside a test. */
export function bench(name: string, fn: () => void): void {
  test(name, async ({ bench: measure }) => {
    await measure(name, fn).run(RUN);
  });
}
