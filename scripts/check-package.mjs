#!/usr/bin/env node
/**
 * Packs the built package and checks that every entry point's types resolve under
 * node10, node16 (ESM and CommonJS) and bundler resolution, and that every exported class
 * carries its own name. Run after `npm run build`.
 */
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const pkg = JSON.parse(readFileSync(join(root, "package.json"), "utf8"));
/** @type {string[]} */
const wrongNames = [];
for (const [key, entry] of Object.entries(pkg.exports)) {
  if (typeof entry === "string") continue;
  const url = pathToFileURL(join(root, entry.import.default)).href;
  const exported = Object.entries(await import(url));
  for (const [name, value] of exported) {
    if (typeof value !== "function" || !/^class\b/.test(String(value))) continue;
    const names = exported.filter(([, other]) => other === value).map(([alias]) => alias);
    if (!names.includes(value.name)) wrongNames.push(`${key} ${name} is named ${value.name}`);
  }
}
if (wrongNames.length > 0) {
  throw new Error(`check-package: classes with the wrong name:\n${wrongNames.join("\n")}`);
}

const dir = mkdtempSync(join(tmpdir(), "deepbox-pack-"));
try {
  const out = execFileSync(
    "npm",
    ["pack", "--ignore-scripts", "--json", "--pack-destination", dir],
    {
      encoding: "utf8",
    }
  );
  const [{ filename }] = JSON.parse(out);
  execFileSync("npx", ["attw", join(dir, filename)], { stdio: "inherit" });
} finally {
  rmSync(dir, { recursive: true, force: true });
}
