import { mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  DataValidationError,
  DeepboxError,
  type DeviceBuffer,
  DeviceError,
  DTypeError,
  decodeSafetensors,
  encodeSafetensors,
  InvalidParameterError,
  type KernelBackend,
  readSafetensorsHeader,
  registerBackend,
  ShapeError,
  unregisterBackend,
} from "../src/core";
import {
  fromSafetensors,
  loadSafetensors,
  parameter,
  saveSafetensors,
  tensor,
  toSafetensors,
} from "../src/ndarray";
import { BatchNorm1d, Linear, Module, ReLU, Sequential } from "../src/nn";

function makeRawSafetensors(
  headerObj: unknown,
  payload: Uint8Array = new Uint8Array(0)
): Uint8Array {
  const headerBytes = new TextEncoder().encode(JSON.stringify(headerObj));
  const out = new Uint8Array(8 + headerBytes.byteLength + payload.byteLength);
  new DataView(out.buffer).setBigUint64(0, BigInt(headerBytes.byteLength), true);
  out.set(headerBytes, 8);
  out.set(payload, 8 + headerBytes.byteLength);
  return out;
}

describe("Safetensors serialization", () => {
  describe("wire format and core codec", () => {
    it("encodes the exact 8-byte LE header length, deterministic JSON header, and LE payload", () => {
      const bytes = encodeSafetensors(
        {
          b: { dtype: "int32", shape: [2], data: new Int32Array([10, -20]) },
          a: { dtype: "float32", shape: [1, 2], data: new Float32Array([1.5, -2.25]) },
        },
        { format: "pt", author: "deepbox" }
      );

      const headerLen = Number(
        new DataView(bytes.buffer, bytes.byteOffset, 8).getBigUint64(0, true)
      );
      const headerJson = new TextDecoder().decode(bytes.subarray(8, 8 + headerLen));
      const parsedHeader = JSON.parse(headerJson) as Record<string, unknown>;

      // Deterministic sorted tensor keys ("a" before "b")
      expect(Object.keys(parsedHeader)).toEqual(["a", "b", "__metadata__"]);
      expect(parsedHeader["a"]).toEqual({
        dtype: "F32",
        shape: [1, 2],
        data_offsets: [0, 8],
      });
      expect(parsedHeader["b"]).toEqual({
        dtype: "I32",
        shape: [2],
        data_offsets: [8, 16],
      });
      expect(parsedHeader["__metadata__"]).toEqual({
        author: "deepbox",
        format: "pt",
      });
      expect(bytes.byteLength).toBe(8 + headerLen + 16);

      const payloadView = new DataView(bytes.buffer, bytes.byteOffset + 8 + headerLen, 16);
      expect(payloadView.getFloat32(0, true)).toBe(1.5);
      expect(payloadView.getFloat32(4, true)).toBe(-2.25);
      expect(payloadView.getInt32(8, true)).toBe(10);
      expect(payloadView.getInt32(12, true)).toBe(-20);
    });

    it("reads header metadata without decoding payloads", () => {
      const w = tensor(
        [
          [1, 2, 3],
          [4, 5, 6],
        ],
        { dtype: "float64" }
      );
      const bytes = toSafetensors({ weight: w }, { model: "demo" });
      const { header, dataOffset } = readSafetensorsHeader(bytes);

      expect(dataOffset).toBeGreaterThan(8);
      expect(header.metadata).toEqual({ model: "demo" });
      expect(header.tensors["weight"]).toEqual({
        dtype: "float64",
        safetensorsDType: "F64",
        shape: [2, 3],
        dataOffsets: [0, 48],
      });
    });

    it("pads headers to an 8-byte boundary and decodes Hugging Face style padded headers", () => {
      const bytes = encodeSafetensors({
        x: { dtype: "float32", shape: [2], data: new Float32Array([3, 4]) },
      });
      const headerLen = Number(
        new DataView(bytes.buffer, bytes.byteOffset, 8).getBigUint64(0, true)
      );
      expect(headerLen % 8).toBe(0);
      expect((8 + headerLen) % 8).toBe(0);
      const rawHeader = new TextDecoder().decode(bytes.subarray(8, 8 + headerLen));
      expect(rawHeader.trimEnd()).toBe(rawHeader.replace(/ +$/, ""));

      // Non-lexicographical tensor order in header + trailing spaces
      const hfHeader = `${JSON.stringify({
        second: { dtype: "U8", shape: [2], data_offsets: [2, 4] },
        first: { dtype: "U8", shape: [2], data_offsets: [0, 2] },
      })}   `;
      const hfHeaderBytes = new TextEncoder().encode(hfHeader);
      const hfBuf = new Uint8Array(8 + hfHeaderBytes.byteLength + 4);
      new DataView(hfBuf.buffer).setBigUint64(0, BigInt(hfHeaderBytes.byteLength), true);
      hfBuf.set(hfHeaderBytes, 8);
      hfBuf.set(new Uint8Array([10, 20, 30, 40]), 8 + hfHeaderBytes.byteLength);

      const decoded = fromSafetensors(hfBuf);
      expect(Array.from(decoded.tensors["first"]!.data as Uint8Array)).toEqual([10, 20]);
      expect(Array.from(decoded.tensors["second"]!.data as Uint8Array)).toEqual([30, 40]);
    });

    it("supports ArrayBuffer and non-zero byteOffset Uint8Array slices", () => {
      const raw = encodeSafetensors({
        x: { dtype: "float32", shape: [3], data: new Float32Array([1, 2, 3]) },
      });

      const ab = new ArrayBuffer(raw.byteLength);
      new Uint8Array(ab).set(raw);
      const fromBuf = decodeSafetensors(ab);
      expect(Array.from(fromBuf.tensors["x"]!.data as Float32Array)).toEqual([1, 2, 3]);

      const padded = new Uint8Array(raw.byteLength + 17);
      padded.fill(0xaa);
      padded.set(raw, 13);
      const slice = padded.subarray(13, 13 + raw.byteLength);
      const fromSlice = decodeSafetensors(slice);
      expect(Array.from(fromSlice.tensors["x"]!.data as Float32Array)).toEqual([1, 2, 3]);
    });
  });

  describe("dtype coverage and edge cases", () => {
    it("round-trips float64, float32, int32, int64, uint8, and bool including edge values", () => {
      const i64Min = -(1n << 63n);
      const i64Max = (1n << 63n) - 1n;

      const bytes = toSafetensors({
        f64: tensor([Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, -0, Math.PI], {
          dtype: "float64",
        }),
        f32: tensor([Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, -0, 1.25], {
          dtype: "float32",
        }),
        i32: tensor([-2147483648, 0, 2147483647], { dtype: "int32" }),
        i64: tensor(new BigInt64Array([i64Min, -1n, 0n, 42n, i64Max])),
        u8: tensor([0, 127, 255], { dtype: "uint8" }),
        b: tensor([false, true, false, true], { dtype: "bool" }),
      });

      const { tensors } = fromSafetensors(bytes);

      const f64 = tensors["f64"]!.data as Float64Array;
      expect(Number.isNaN(f64[0]!)).toBe(true);
      expect(f64[1]).toBe(Number.POSITIVE_INFINITY);
      expect(f64[2]).toBe(Number.NEGATIVE_INFINITY);
      expect(Object.is(f64[3], -0)).toBe(true);
      expect(f64[4]).toBe(Math.PI);

      const f32 = tensors["f32"]!.data as Float32Array;
      expect(Number.isNaN(f32[0]!)).toBe(true);
      expect(f32[1]).toBe(Number.POSITIVE_INFINITY);
      expect(f32[2]).toBe(Number.NEGATIVE_INFINITY);
      expect(Object.is(f32[3], -0)).toBe(true);
      expect(f32[4]).toBe(1.25);

      expect(Array.from(tensors["i32"]!.data as Int32Array)).toEqual([-2147483648, 0, 2147483647]);
      expect(Array.from(tensors["i64"]!.data as BigInt64Array)).toEqual([
        i64Min,
        -1n,
        0n,
        42n,
        i64Max,
      ]);
      expect(Array.from(tensors["u8"]!.data as Uint8Array)).toEqual([0, 127, 255]);
      expect(tensors["b"]!.dtype).toBe("bool");
      expect(Array.from(tensors["b"]!.data as Uint8Array)).toEqual([0, 1, 0, 1]);
    });

    it("round-trips float16 and bfloat16 with IEEE-754 half-precision semantics", () => {
      const f16Vals = [
        0,
        -0,
        1,
        -2.5,
        65504,
        65520,
        2 ** -24,
        Number.NaN,
        Number.POSITIVE_INFINITY,
        Number.NEGATIVE_INFINITY,
      ];
      const bf16Vals = [0, -0, 1.5, -3.25, 1e30, Number.NaN, Number.POSITIVE_INFINITY];

      const bytes = toSafetensors({
        half: tensor(f16Vals, { dtype: "float16" }),
        bf: tensor(bf16Vals, { dtype: "bfloat16" }),
      });

      const { header } = readSafetensorsHeader(bytes);
      expect(header.tensors["bf"]?.safetensorsDType).toBe("BF16");
      expect(header.tensors["bf"]?.dataOffsets).toEqual([0, bf16Vals.length * 2]);
      expect(header.tensors["half"]?.safetensorsDType).toBe("F16");
      expect(header.tensors["half"]?.dataOffsets).toEqual([
        bf16Vals.length * 2,
        bf16Vals.length * 2 + f16Vals.length * 2,
      ]);

      const { tensors } = fromSafetensors(bytes);
      expect(tensors["half"]!.dtype).toBe("float16");
      expect(tensors["bf"]!.dtype).toBe("bfloat16");

      const halfOut = tensors["half"]!.data as Float32Array;
      expect(Object.is(halfOut[0], 0)).toBe(true);
      expect(Object.is(halfOut[1], -0)).toBe(true);
      expect(halfOut[2]).toBe(1);
      expect(halfOut[3]).toBe(-2.5);
      expect(halfOut[4]).toBe(65504);
      expect(halfOut[5]).toBe(Number.POSITIVE_INFINITY); // 65520 overflows binary16
      expect(halfOut[6]).toBe(2 ** -24); // smallest positive subnormal
      expect(Number.isNaN(halfOut[7]!)).toBe(true);
      expect(halfOut[8]).toBe(Number.POSITIVE_INFINITY);
      expect(halfOut[9]).toBe(Number.NEGATIVE_INFINITY);

      const bfOut = tensors["bf"]!.data as Float32Array;
      expect(Object.is(bfOut[0], 0)).toBe(true);
      expect(Object.is(bfOut[1], -0)).toBe(true);
      expect(bfOut[2]).toBe(1.5);
      expect(bfOut[3]).toBe(-3.25);
      expect(bfOut[4]).toBeCloseTo(1e30, -28);
      expect(Number.isNaN(bfOut[5]!)).toBe(true);
      expect(bfOut[6]).toBe(Number.POSITIVE_INFINITY);
    });

    it("handles 0-D scalars, 0-element tensors, and empty tensor maps", () => {
      const emptyNoMeta = toSafetensors({});
      const decodedEmpty = fromSafetensors(emptyNoMeta);
      expect(decodedEmpty.tensors).toEqual({});
      expect(decodedEmpty.metadata).toEqual({});

      const emptyWithMeta = toSafetensors({}, { note: "empty" });
      const decodedEmptyMeta = fromSafetensors(emptyWithMeta);
      expect(decodedEmptyMeta.tensors).toEqual({});
      expect(decodedEmptyMeta.metadata).toEqual({ note: "empty" });

      const scalar = tensor(42, { dtype: "float32" });
      const zeroShape = tensor([], { dtype: "int32" }).reshape([0, 3]);
      const bytes = toSafetensors({ scalar, zeroShape });
      const out = fromSafetensors(bytes);
      expect(out.tensors["scalar"]!.shape).toEqual([]);
      expect(out.tensors["scalar"]!.item()).toBe(42);
      expect(out.tensors["zeroShape"]!.shape).toEqual([0, 3]);
      expect(out.tensors["zeroShape"]!.size).toBe(0);
    });

    it("materializes transposed, sliced, and offset views in row-major order", () => {
      const base = tensor(
        [
          [1, 2, 3],
          [4, 5, 6],
        ],
        { dtype: "float32" }
      );
      const transposed = base.transpose(); // shape [3, 2], non-contiguous
      const sliced = base.slice({ start: 0, end: 2 }, { start: 1, end: 3 }); // shape [2, 2], offset + non-contiguous
      const rowOffset = base.slice({ start: 1, end: 2 }, { start: 0, end: 3 }); // contiguous with non-zero offset

      const int64Base = tensor(new BigInt64Array([10n, 20n, 30n, 40n])).reshape([2, 2]);
      const int64T = int64Base.transpose();

      const bytes = toSafetensors({ transposed, sliced, rowOffset, int64T });
      const { tensors } = fromSafetensors(bytes);

      expect(tensors["transposed"]!.shape).toEqual([3, 2]);
      expect(tensors["transposed"]!.toArray()).toEqual([
        [1, 4],
        [2, 5],
        [3, 6],
      ]);
      expect(tensors["sliced"]!.shape).toEqual([2, 2]);
      expect(tensors["sliced"]!.toArray()).toEqual([
        [2, 3],
        [5, 6],
      ]);
      expect(tensors["rowOffset"]!.shape).toEqual([1, 3]);
      expect(tensors["rowOffset"]!.toArray()).toEqual([[4, 5, 6]]);
      expect(tensors["int64T"]!.toArray()).toEqual([
        [10n, 30n],
        [20n, 40n],
      ]);
    });
  });

  describe("file I/O", () => {
    it("saves and loads .safetensors files atomically without leaving temp files", async () => {
      const dir = mkdtempSync(join(tmpdir(), "deepbox-safetensors-"));
      const filePath = join(dir, "weights.safetensors");
      try {
        const w = tensor(
          [
            [1, 2],
            [3, 4],
          ],
          { dtype: "float32" }
        );
        const b = tensor([0.5, -0.5], { dtype: "float32" });
        await saveSafetensors(filePath, { w, b }, { framework: "deepbox" });

        expect(readdirSync(dir)).toEqual(["weights.safetensors"]);

        const loaded = await loadSafetensors(filePath);
        expect(loaded.metadata).toEqual({ framework: "deepbox" });
        expect(loaded.tensors["w"]!.toArray()).toEqual([
          [1, 2],
          [3, 4],
        ]);
        expect(loaded.tensors["b"]!.toArray()).toEqual([0.5, -0.5]);
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });

    it("rejects empty paths, missing files, failed directory writes, and corrupt files on disk", async () => {
      await expect(saveSafetensors("", {})).rejects.toThrow(InvalidParameterError);
      await expect(loadSafetensors("")).rejects.toThrow(InvalidParameterError);
      await expect(
        loadSafetensors(join(tmpdir(), "deepbox-nonexistent-safetensors-file.safetensors"))
      ).rejects.toThrow(DeepboxError);

      const dir = mkdtempSync(join(tmpdir(), "deepbox-safetensors-err-"));
      try {
        const missingDirTarget = join(dir, "missing-subdir", "weights.safetensors");
        await expect(saveSafetensors(missingDirTarget, { a: tensor([1, 2]) })).rejects.toThrow(
          DeepboxError
        );

        const corruptFile = join(dir, "corrupt.safetensors");
        writeFileSync(corruptFile, new Uint8Array([1, 2, 3, 4]));
        await expect(loadSafetensors(corruptFile)).rejects.toThrow(DataValidationError);
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    });
  });

  describe("nn.Module integration", () => {
    it("round-trips Sequential model parameters and BatchNorm running buffers", () => {
      const src = new Sequential(
        new Linear(4, 3),
        new BatchNorm1d(3),
        new ReLU(),
        new Linear(3, 2)
      );
      const x = tensor(
        [
          [1, 2, 3, 4],
          [5, 6, 7, 8],
        ],
        { dtype: "float32" }
      );
      src.train(true);
      src.forward(x);
      src.eval();
      const expected = src.forward(x).toArray();

      const bytes = src.toSafetensors({ epoch: "10" });
      const { header } = readSafetensorsHeader(bytes);
      expect(header.metadata).toEqual({ epoch: "10" });

      const dst = new Sequential(
        new Linear(4, 3),
        new BatchNorm1d(3),
        new ReLU(),
        new Linear(3, 2)
      );
      dst.eval();
      const res = dst.loadSafetensors(bytes);
      expect(res.missingKeys).toEqual([]);
      expect(res.unexpectedKeys).toEqual([]);
      expect(dst.forward(x).toArray()).toEqual(expected);
    });

    it("handles tied parameters, non-persistent buffers, strict=false, and atomic validation failures", () => {
      class CustomNet extends Module {
        readonly l1 = new Linear(2, 2);
        readonly tied = parameter([
          [0.5, -0.5],
          [1.5, -1.5],
        ]);

        constructor() {
          super();
          this.registerModule("l1", this.l1);
          this.registerParameter("tied_a", this.tied);
          this.registerParameter("tied_b", this.tied);
          this.registerBuffer("step_buf", tensor([7], { dtype: "int32" }));
          this.registerBuffer("scratch_buf", tensor([99], { dtype: "int32" }), {
            persistent: false,
          });
        }

        forward(input: ReturnType<typeof tensor>) {
          return this.l1.forward(input);
        }
      }

      const m1 = new CustomNet();
      const m2 = new CustomNet();
      const bytes = m1.toSafetensors();
      const { header } = readSafetensorsHeader(bytes);
      expect(Object.hasOwn(header.tensors, "tied_a")).toBe(true);
      expect(Object.hasOwn(header.tensors, "tied_b")).toBe(true);
      expect(Object.hasOwn(header.tensors, "step_buf")).toBe(true);
      expect(Object.hasOwn(header.tensors, "scratch_buf")).toBe(false);

      // Non-persistent buffer present in file is ignored even when strict=true
      const withScratch = toSafetensors({
        ...fromSafetensors(bytes).tensors,
        scratch_buf: tensor([123], { dtype: "int32" }),
      });
      expect(m2.loadSafetensors(withScratch)).toEqual({ missingKeys: [], unexpectedKeys: [] });

      // Missing and unexpected keys under strict=true throw, strict=false succeeds with report
      const partial = toSafetensors({
        tied_a: tensor(
          [
            [1, 0],
            [0, 1],
          ],
          { dtype: "float32" }
        ),
        extra_weight: tensor([1, 2], { dtype: "float32" }),
      });
      expect(() => m2.loadSafetensors(partial)).toThrow(InvalidParameterError);

      const nonStrictRes = m2.loadSafetensors(partial, { strict: false });
      expect(nonStrictRes.missingKeys).toContain("l1.bias");
      expect(nonStrictRes.missingKeys).toContain("step_buf");
      expect(nonStrictRes.unexpectedKeys).toEqual(["extra_weight"]);
      expect(m2.tied.tensor.toArray()).toEqual([
        [1, 0],
        [0, 1],
      ]);

      // Atomic validation failure: if second tensor mismatches shape/dtype, first tensor stays intact
      const decodedM1 = fromSafetensors(bytes).tensors;
      const badShape = toSafetensors({
        ...decodedM1,
        tied_a: tensor(
          [
            [9, 9],
            [9, 9],
          ],
          { dtype: "float32" }
        ),
        "l1.bias": tensor([1, 2, 3], { dtype: "float32" }),
      });
      expect(() => m2.loadSafetensors(badShape)).toThrow(ShapeError);
      expect(m2.tied.tensor.toArray()).toEqual([
        [1, 0],
        [0, 1],
      ]);

      const badDtype = toSafetensors({
        ...decodedM1,
        tied_a: tensor(
          [
            [9, 9],
            [9, 9],
          ],
          { dtype: "float64" }
        ),
      });
      expect(() => m2.loadSafetensors(badDtype)).toThrow(DTypeError);
      expect(m2.tied.tensor.toArray()).toEqual([
        [1, 0],
        [0, 1],
      ]);
    });

    it("rejects non-boolean strict option and duplicate param/buffer names", () => {
      class DuplicateNameModule extends Module {
        constructor() {
          super();
          this.registerParameter("dup", parameter([1, 2]));
          this.registerBuffer("dup", tensor([3, 4]));
        }
        forward(x: ReturnType<typeof tensor>) {
          return x;
        }
      }
      const mod = new DuplicateNameModule();
      expect(() => mod.toSafetensors()).toThrow(InvalidParameterError);

      const linear = new Linear(2, 2);
      const bytes = linear.toSafetensors();
      expect(() => linear.loadSafetensors(bytes, { strict: "yes" as unknown as boolean })).toThrow(
        InvalidParameterError
      );
    });

    it("loads into strided targets, int64 buffers, and non-zero offset views", () => {
      class StridedModule extends Module {
        readonly stridedParam = parameter(
          tensor([
            [1, 2],
            [3, 4],
          ]).transpose()
        );
        readonly i64Contig = tensor(new BigInt64Array([1n, 2n]));
        readonly i64Strided = tensor(new BigInt64Array([10n, 20n, 30n, 40n]))
          .reshape([2, 2])
          .transpose();

        constructor() {
          super();
          this.registerParameter("p", this.stridedParam);
          this.registerBuffer("b_contig", this.i64Contig);
          this.registerBuffer("b_strided", this.i64Strided);
        }

        forward(x: ReturnType<typeof tensor>) {
          return x;
        }
      }

      const m = new StridedModule();
      const payload = toSafetensors({
        p: tensor([
          [9, 8],
          [7, 6],
        ]),
        b_contig: tensor(new BigInt64Array([100n, 200n])),
        b_strided: tensor(new BigInt64Array([-1n, -2n, -3n, -4n])).reshape([2, 2]),
      });

      m.loadSafetensors(payload);
      expect(m.stridedParam.tensor.toArray()).toEqual([
        [9, 8],
        [7, 6],
      ]);
      expect(Array.from(m.i64Contig.data as BigInt64Array)).toEqual([100n, 200n]);
      expect(m.i64Strided.toArray()).toEqual([
        [-1n, -2n],
        [-3n, -4n],
      ]);
    });

    it("rejects non-host device tensors with DeviceError in both toSafetensors and Module.loadSafetensors", async () => {
      const notImplemented = (): never => {
        throw new DeviceError("stub kernel not implemented");
      };
      const stubBackend: KernelBackend = {
        info: () => ({ device: "webgpu", name: "stub-webgpu", available: true, capabilities: [] }),
        supports: () => true,
        init: async () => {},
        dispose: () => {},
        upload(data, dtype): DeviceBuffer {
          return {
            device: "webgpu",
            byteLength: data.byteLength,
            size: data.length,
            dtype: dtype ?? "float32",
          };
        },
        download: async () => new Float32Array(0),
        free: () => {},
        fill: notImplemented,
        binary: notImplemented,
        unary: notImplemented,
        matmul: notImplemented,
        reduce: notImplemented,
        reduceAxis: notImplemented,
        matmulBatched: notImplemented,
        ternary: notImplemented,
        im2col: notImplemented,
        col2im: notImplemented,
        pool2d: notImplemented,
        pool2dBackward: notImplemented,
      };

      registerBackend("webgpu", stubBackend);
      try {
        const gpuTensor = tensor([1, 2, 3], { device: "webgpu" });
        expect(() => toSafetensors({ w: gpuTensor })).toThrow(DeviceError);
        gpuTensor.dispose();

        const layer = new Linear(2, 2);
        const cpuBytes = layer.toSafetensors();
        await layer.to("webgpu");
        expect(() => layer.loadSafetensors(cpuBytes)).toThrow(DeviceError);
      } finally {
        unregisterBackend("webgpu");
      }
    });
  });

  describe("security and validation", () => {
    it("rejects truncated headers, zero header length, oversized headers, and bad options", () => {
      expect(() => decodeSafetensors(new Uint8Array(0))).toThrow(DataValidationError);
      expect(() => decodeSafetensors(new Uint8Array(7))).toThrow(DataValidationError);

      const zeroLen = new Uint8Array(8);
      expect(() => decodeSafetensors(zeroLen)).toThrow(DataValidationError);

      const tooLong = new Uint8Array(16);
      new DataView(tooLong.buffer).setBigUint64(0, 100n, true);
      expect(() => decodeSafetensors(tooLong)).toThrow(DataValidationError);

      const valid = toSafetensors({ a: tensor([1, 2]) });
      expect(() => decodeSafetensors(valid, { maxHeaderSize: 4 })).toThrow(DataValidationError);
      expect(() => decodeSafetensors(valid, { maxHeaderSize: 0 })).toThrow(InvalidParameterError);
      expect(() => decodeSafetensors(valid, { maxHeaderSize: 1.5 })).toThrow(InvalidParameterError);
      expect(() => decodeSafetensors("bad" as unknown as Uint8Array)).toThrow(
        InvalidParameterError
      );
    });

    it("rejects malformed UTF-8, invalid JSON, and non-object JSON headers", () => {
      const badUtf8 = new Uint8Array(10);
      new DataView(badUtf8.buffer).setBigUint64(0, 2n, true);
      badUtf8[8] = 0xff;
      badUtf8[9] = 0xfe;
      expect(() => decodeSafetensors(badUtf8)).toThrow(DataValidationError);

      const badJsonBytes = new TextEncoder().encode("{not json");
      const badJsonBuf = new Uint8Array(8 + badJsonBytes.byteLength);
      new DataView(badJsonBuf.buffer).setBigUint64(0, BigInt(badJsonBytes.byteLength), true);
      badJsonBuf.set(badJsonBytes, 8);
      expect(() => decodeSafetensors(badJsonBuf)).toThrow(DataValidationError);

      expect(() => decodeSafetensors(makeRawSafetensors([1, 2, 3]))).toThrow(DataValidationError);
    });

    it("blocks prototype pollution keys and reserved __metadata__ misuse", () => {
      const protoHeader = new TextEncoder().encode(
        '{"__proto__":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
      );
      const protoPayload = new Uint8Array(8 + protoHeader.byteLength + 4);
      new DataView(protoPayload.buffer).setBigUint64(0, BigInt(protoHeader.byteLength), true);
      protoPayload.set(protoHeader, 8);
      expect(() => decodeSafetensors(protoPayload)).toThrow(DataValidationError);

      const ctorPayload = makeRawSafetensors({
        constructor: { dtype: "F32", shape: [0], data_offsets: [0, 0] },
      });
      expect(() => decodeSafetensors(ctorPayload)).toThrow(DataValidationError);

      const badMetaProto = new TextEncoder().encode('{"__metadata__":{"__proto__":"evil"}}');
      const badMetaBuf = new Uint8Array(8 + badMetaProto.byteLength);
      new DataView(badMetaBuf.buffer).setBigUint64(0, BigInt(badMetaProto.byteLength), true);
      badMetaBuf.set(badMetaProto, 8);
      expect(() => decodeSafetensors(badMetaBuf)).toThrow(DataValidationError);

      expect(() =>
        encodeSafetensors({
          __metadata__: { dtype: "float32", shape: [1], data: new Float32Array([1]) },
        })
      ).toThrow(DataValidationError);

      const objWithProto = JSON.parse('{"__proto__": null}') as Record<string, unknown>;
      expect(() => encodeSafetensors(objWithProto as never)).toThrow(DataValidationError);
      expect(() => toSafetensors(objWithProto as never)).toThrow(InvalidParameterError);
    });

    it("rejects invalid metadata, unknown or unsupported dtypes, and invalid descriptors", () => {
      expect(() => decodeSafetensors(makeRawSafetensors({ __metadata__: "bad" }))).toThrow(
        DataValidationError
      );
      expect(() => decodeSafetensors(makeRawSafetensors({ __metadata__: { k: 123 } }))).toThrow(
        DataValidationError
      );
      expect(() => decodeSafetensors(makeRawSafetensors({ a: "not-an-object" }))).toThrow(
        DataValidationError
      );

      for (const ext of ["I8", "I16", "U16", "U32", "U64", "F8_E4M3", "F8_E5M2"]) {
        expect(() =>
          decodeSafetensors(
            makeRawSafetensors({ a: { dtype: ext, shape: [0], data_offsets: [0, 0] } })
          )
        ).toThrow(DTypeError);
      }

      expect(() =>
        decodeSafetensors(
          makeRawSafetensors({ a: { dtype: "UNKNOWN", shape: [0], data_offsets: [0, 0] } })
        )
      ).toThrow(DataValidationError);

      expect(() =>
        decodeSafetensors(
          makeRawSafetensors({ a: { dtype: "F32", shape: [-1], data_offsets: [0, 0] } })
        )
      ).toThrow(DataValidationError);

      expect(() =>
        decodeSafetensors(
          makeRawSafetensors(
            { a: { dtype: "F32", shape: [1], data_offsets: [0, 2] } },
            new Uint8Array(2)
          )
        )
      ).toThrow(DataValidationError);

      expect(() =>
        decodeSafetensors(
          makeRawSafetensors({ a: { dtype: 123, shape: [0], data_offsets: [0, 0] } })
        )
      ).toThrow(DataValidationError);
      expect(() =>
        decodeSafetensors(
          makeRawSafetensors({ a: { dtype: "F32", shape: "bad", data_offsets: [0, 0] } })
        )
      ).toThrow(DataValidationError);
      expect(() =>
        decodeSafetensors(
          makeRawSafetensors({ a: { dtype: "F32", shape: [1e9, 1e9], data_offsets: [0, 0] } })
        )
      ).toThrow(ShapeError);
      expect(() =>
        decodeSafetensors(
          makeRawSafetensors({ a: { dtype: "F32", shape: [0], data_offsets: [0] } })
        )
      ).toThrow(DataValidationError);
      expect(() =>
        decodeSafetensors(
          makeRawSafetensors({ a: { dtype: "F32", shape: [0], data_offsets: [4, 2] } })
        )
      ).toThrow(DataValidationError);
      expect(() =>
        decodeSafetensors(
          makeRawSafetensors({ a: { dtype: "F32", shape: [1], data_offsets: [0, 999] } })
        )
      ).toThrow(DataValidationError);
    });

    it("rejects overlapping intervals, gaps, trailing bytes, and invalid BOOL values", () => {
      const overlap = makeRawSafetensors(
        {
          a: { dtype: "U8", shape: [2], data_offsets: [0, 2] },
          b: { dtype: "U8", shape: [2], data_offsets: [1, 3] },
        },
        new Uint8Array([1, 2, 3])
      );
      expect(() => decodeSafetensors(overlap)).toThrow(DataValidationError);

      const gap = makeRawSafetensors(
        {
          a: { dtype: "U8", shape: [1], data_offsets: [0, 1] },
          b: { dtype: "U8", shape: [1], data_offsets: [2, 3] },
        },
        new Uint8Array([1, 0, 3])
      );
      expect(() => decodeSafetensors(gap)).toThrow(DataValidationError);

      const trailing = makeRawSafetensors(
        { a: { dtype: "U8", shape: [1], data_offsets: [0, 1] } },
        new Uint8Array([1, 99])
      );
      expect(() => decodeSafetensors(trailing)).toThrow(DataValidationError);

      const emptyWithTrailing = makeRawSafetensors({}, new Uint8Array([1]));
      expect(() => decodeSafetensors(emptyWithTrailing)).toThrow(DataValidationError);

      const badBool = makeRawSafetensors(
        { b: { dtype: "BOOL", shape: [2], data_offsets: [0, 2] } },
        new Uint8Array([0, 2])
      );
      expect(() => decodeSafetensors(badBool)).toThrow(DataValidationError);
    });

    it("rejects invalid encode inputs, mismatched TypedArrays, and string tensors", () => {
      expect(() => toSafetensors({ s: tensor(["hello"]) })).toThrow(DTypeError);
      expect(() => toSafetensors("bad" as unknown as Record<string, never>)).toThrow(
        InvalidParameterError
      );
      expect(() => toSafetensors({ x: 123 as unknown as ReturnType<typeof tensor> })).toThrow(
        InvalidParameterError
      );
      expect(() =>
        encodeSafetensors({
          x: { dtype: "float32", shape: [2], data: new Int32Array([1, 2]) },
        })
      ).toThrow(DTypeError);
      expect(() =>
        encodeSafetensors({
          x: { dtype: "float32", shape: [3], data: new Float32Array([1, 2]) },
        })
      ).toThrow(ShapeError);
      expect(() =>
        encodeSafetensors(
          { x: { dtype: "float32", shape: [1], data: new Float32Array([1]) } },
          { bad: 123 as unknown as string }
        )
      ).toThrow(InvalidParameterError);
      expect(() => encodeSafetensors([] as unknown as Record<string, never>)).toThrow(
        InvalidParameterError
      );
      expect(() => encodeSafetensors({ x: "bad" as unknown as never })).toThrow(
        InvalidParameterError
      );
      expect(() =>
        encodeSafetensors({
          x: { dtype: "complex64", shape: [0], data: new Float32Array(0) },
        })
      ).toThrow(DTypeError);
      expect(() =>
        encodeSafetensors({
          x: { dtype: "float32", shape: "bad" as unknown as number[], data: new Float32Array(0) },
        })
      ).toThrow(ShapeError);
      expect(() =>
        encodeSafetensors({
          x: { dtype: "float32", shape: [-1], data: new Float32Array(0) },
        })
      ).toThrow(ShapeError);
      expect(() =>
        encodeSafetensors({
          x: { dtype: "float32", shape: [1e9, 1e9], data: new Float32Array(0) },
        })
      ).toThrow(ShapeError);
      expect(() =>
        encodeSafetensors(
          { x: { dtype: "float32", shape: [1], data: new Float32Array([1]) } },
          [] as unknown as Record<string, string>
        )
      ).toThrow(InvalidParameterError);

      // Empty metadata object is omitted cleanly from the wire header
      const noMetaBytes = encodeSafetensors(
        { x: { dtype: "float32", shape: [1], data: new Float32Array([1]) } },
        {}
      );
      expect(readSafetensorsHeader(noMetaBytes).header.metadata).toEqual({});
    });
  });
});
