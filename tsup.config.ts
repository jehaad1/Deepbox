import { defineConfig } from "tsup";

export default defineConfig({
  // The root entry (dist/index.js and dist/index.cjs) is written by
  // scripts/write-root-entry.mjs as re-exports of these subpath builds.
  entry: {
    "core/index": "src/core/index.ts",
    "ndarray/index": "src/ndarray/index.ts",
    "linalg/index": "src/linalg/index.ts",
    "dataframe/index": "src/dataframe/index.ts",
    "stats/index": "src/stats/index.ts",
    "metrics/index": "src/metrics/index.ts",
    "preprocess/index": "src/preprocess/index.ts",
    "ml/index": "src/ml/index.ts",
    "nn/index": "src/nn/index.ts",
    "optim/index": "src/optim/index.ts",
    "random/index": "src/random/index.ts",
    "plot/index": "src/plot/index.ts",
    "datasets/index": "src/datasets/index.ts",
  },
  // Build ESM once and expose CommonJS via thin require(esm) entry wrappers written by
  // scripts/write-root-entry.mjs (supported natively since Node 22.12.0, matching engines.node,
  // and eliminates the dual-package hazard while halving shipped JS size).
  format: ["esm"],
  dts: false,
  splitting: true,
  // Sourcemaps reference ../src, which is not shipped in the npm package, so
  // emitting them would only add broken maps to the tarball.
  sourcemap: false,
  clean: true,
  treeshake: true,
  // Minify whitespace and syntax without identifier mangling: preserves exact class/function
  // names (Module.summary, makePipeline, stack traces) without emitting top-level __name()
  // calls that defeat downstream consumer tree-shaking.
  esbuildOptions(options) {
    options.minifyWhitespace = true;
    options.minifySyntax = true;
    options.minifyIdentifiers = false;
  },
  target: "es2024",
});
