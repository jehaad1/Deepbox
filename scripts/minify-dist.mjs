#!/usr/bin/env node
/**
 * Finishes the JavaScript that tsup wrote to `dist`:
 *
 * 1. Restores class names. esbuild turns a class that refers to itself into
 *    `Tensor = class _Tensor { ... }`, so `Tensor.name` would be `_Tensor`. That name shows in
 *    logs, in `Module.summary()` and in the step names of `makePipeline`.
 * 2. Shortens the names of local variables. The names of functions, classes, properties and
 *    everything at the top level stay, so stack traces and tree shaking are not affected.
 */
import { readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { minify } from "terser";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const dist = join(root, "dist");

/** @param {string} dir @returns {string[]} */
function listScripts(dir) {
  return readdirSync(dir).flatMap((name) => {
    const full = join(dir, name);
    if (statSync(full).isDirectory()) return listScripts(full);
    return name.endsWith(".js") ? [full] : [];
  });
}

/**
 * The inner name is visible only inside its class, where the outer name means the same class.
 *
 * @param {string} source
 * @param {string} file
 */
function restoreClassNames(source, file) {
  let result = source;
  let restored = 0;
  for (const [, name, inner] of source.matchAll(/(?<![\w$.])([\w$]+)=class (_[\w$]+)(?=[ {])/g)) {
    if (!inner.startsWith(`_${name}`) || !/^\d*$/.test(inner.slice(name.length + 1))) continue;
    if (new RegExp(`["'\`]${inner}["'\`]`).test(source)) {
      throw new Error(`minify-dist: "${inner}" is also a string in ${relative(root, file)}`);
    }
    result = result.replace(new RegExp(`(?<![\\w$.])${inner}(?![\\w$])`, "g"), name);
    restored++;
  }
  return { result, restored };
}

let before = 0;
let after = 0;
let names = 0;
for (const file of listScripts(dist)) {
  const source = readFileSync(file, "utf8");
  const { result, restored } = restoreClassNames(source, file);
  const { code } = await minify(result, {
    parse: { module: true },
    compress: false,
    mangle: { keep_classnames: true, keep_fnames: true, toplevel: false },
    format: { ecma: 2020 },
  });
  if (!code && source) throw new Error(`minify-dist: no output for ${relative(root, file)}`);
  writeFileSync(file, code ?? "");
  before += source.length;
  after += (code ?? "").length;
  names += restored;
}

console.log(`minify-dist: ${names} class names restored, ${before} to ${after} bytes`);
