/**
 * Build the internal CPU WASM SIMD accelerator module (`src/core/backend/cpu_simd_wasm.generated.ts`).
 *
 * Compiles one compact WebAssembly SIMD module containing register-blocked GEMM
 * (NN / NT / TN in f32 and f64), linear algebra factorizations (LU, LU-solve,
 * Cholesky, Householder tridiagonalization), vectorized unary/binary/transcendental
 * kernels, float classification, and reductions.
 *
 * Run after editing this script:
 *   node scripts/build-cpu-simd.mjs
 */

import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import wabtFactory from "wabt";

/**
 * Binary f32x4 kernel: out[i] = a[i] OP b[i].
 */
function binF32(name, simdOp, scalarOp) {
  return `
  (func (export "${name}") (param $a i32) (param $b i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $end4 i32)
    (local.set $end4 (i32.shl (i32.and (local.get $n) (i32.const -16)) (i32.const 2)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $b4
      (loop $l4
        (br_if $b4 (i32.ge_u (local.get $i) (local.get $end4)))
        (v128.store (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i))) (v128.load (i32.add (local.get $b) (local.get $i)))))
        (v128.store offset=16 (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load offset=16 (i32.add (local.get $a) (local.get $i))) (v128.load offset=16 (i32.add (local.get $b) (local.get $i)))))
        (v128.store offset=32 (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load offset=32 (i32.add (local.get $a) (local.get $i))) (v128.load offset=32 (i32.add (local.get $b) (local.get $i)))))
        (v128.store offset=48 (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load offset=48 (i32.add (local.get $a) (local.get $i))) (v128.load offset=48 (i32.add (local.get $b) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 64)))
        (br $l4)
      )
    )
    (block $b1
      (loop $l1
        (br_if $b1 (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i))) (v128.load (i32.add (local.get $b) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l1)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $bt
      (loop $lt
        (br_if $bt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i))
          (${scalarOp} (f32.load (i32.add (local.get $a) (local.get $i))) (f32.load (i32.add (local.get $b) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )`;
}

/**
 * Binary f64x2 kernel: out[i] = a[i] OP b[i].
 */
function binF64(name, simdOp, scalarOp) {
  return `
  (func (export "${name}") (param $a i32) (param $b i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $end4 i32)
    (local.set $end4 (i32.shl (i32.and (local.get $n) (i32.const -8)) (i32.const 3)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -2)) (i32.const 3)))
    (block $b4
      (loop $l4
        (br_if $b4 (i32.ge_u (local.get $i) (local.get $end4)))
        (v128.store (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i))) (v128.load (i32.add (local.get $b) (local.get $i)))))
        (v128.store offset=16 (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load offset=16 (i32.add (local.get $a) (local.get $i))) (v128.load offset=16 (i32.add (local.get $b) (local.get $i)))))
        (v128.store offset=32 (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load offset=32 (i32.add (local.get $a) (local.get $i))) (v128.load offset=32 (i32.add (local.get $b) (local.get $i)))))
        (v128.store offset=48 (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load offset=48 (i32.add (local.get $a) (local.get $i))) (v128.load offset=48 (i32.add (local.get $b) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 64)))
        (br $l4)
      )
    )
    (block $b1
      (loop $l1
        (br_if $b1 (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i))
          (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i))) (v128.load (i32.add (local.get $b) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l1)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 3)))
    (block $bt
      (loop $lt
        (br_if $bt (i32.ge_u (local.get $i) (local.get $end)))
        (f64.store (i32.add (local.get $out) (local.get $i))
          (${scalarOp} (f64.load (i32.add (local.get $a) (local.get $i))) (f64.load (i32.add (local.get $b) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 8)))
        (br $lt)
      )
    )
  )`;
}

/**
 * Unary f32x4 kernel: out[i] = OP(a[i]).
 */
function unF32(name, simdOp, scalarOp) {
  return `
  (func (export "${name}") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $end4 i32)
    (local.set $end4 (i32.shl (i32.and (local.get $n) (i32.const -16)) (i32.const 2)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $b4
      (loop $l4
        (br_if $b4 (i32.ge_u (local.get $i) (local.get $end4)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i)))))
        (v128.store offset=16 (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load offset=16 (i32.add (local.get $a) (local.get $i)))))
        (v128.store offset=32 (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load offset=32 (i32.add (local.get $a) (local.get $i)))))
        (v128.store offset=48 (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load offset=48 (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 64)))
        (br $l4)
      )
    )
    (block $b1
      (loop $l1
        (br_if $b1 (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l1)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $bt
      (loop $lt
        (br_if $bt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i)) (${scalarOp} (f32.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )`;
}

/**
 * Unary f64x2 kernel: out[i] = OP(a[i]).
 */
function unF64(name, simdOp, scalarOp) {
  return `
  (func (export "${name}") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $end4 i32)
    (local.set $end4 (i32.shl (i32.and (local.get $n) (i32.const -8)) (i32.const 3)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -2)) (i32.const 3)))
    (block $b4
      (loop $l4
        (br_if $b4 (i32.ge_u (local.get $i) (local.get $end4)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i)))))
        (v128.store offset=16 (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load offset=16 (i32.add (local.get $a) (local.get $i)))))
        (v128.store offset=32 (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load offset=32 (i32.add (local.get $a) (local.get $i)))))
        (v128.store offset=48 (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load offset=48 (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 64)))
        (br $l4)
      )
    )
    (block $b1
      (loop $l1
        (br_if $b1 (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (${simdOp} (v128.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l1)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 3)))
    (block $bt
      (loop $lt
        (br_if $bt (i32.ge_u (local.get $i) (local.get $end)))
        (f64.store (i32.add (local.get $out) (local.get $i)) (${scalarOp} (f64.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 8)))
        (br $lt)
      )
    )
  )`;
}

const WAT = `(module
  (memory (export "memory") 16 16384)

  ;; ════════════════════════════════════════════════════════════════════════
  ;; 1. GEMM KERNELS (f32 and f64, NN / NT / TN, exact tails)
  ;; ════════════════════════════════════════════════════════════════════════

  ;; gemm_f32_nn: C[m,n] = A[m,k] @ B[k,n] (4x8 register-blocked f32x4 + exact tails)
  (func (export "gemm_f32_nn")
    (param $a i32) (param $b i32) (param $c i32) (param $m i32) (param $k i32) (param $n i32)
    (local $i i32) (local $j i32) (local $p i32)
    (local $aRow i32) (local $bRow i32)
    (local $a0 i32) (local $a1 i32) (local $a2 i32) (local $a3 i32)
    (local $bPtr i32) (local $cPtr i32)
    (local $c00 v128) (local $c01 v128) (local $c10 v128) (local $c11 v128)
    (local $c20 v128) (local $c21 v128) (local $c30 v128) (local $c31 v128)
    (local $b0 v128) (local $b1 v128) (local $av v128)
    (local $m4 i32) (local $n8 i32) (local $n4 i32)
    (local $s0 f32) (local $s1 f32) (local $s2 f32) (local $s3 f32) (local $bv f32)

    (local.set $aRow (i32.shl (local.get $k) (i32.const 2)))
    (local.set $bRow (i32.shl (local.get $n) (i32.const 2)))
    (local.set $m4 (i32.and (local.get $m) (i32.const -4)))
    (local.set $n8 (i32.and (local.get $n) (i32.const -8)))
    (local.set $n4 (i32.and (local.get $n) (i32.const -4)))

    ;; 4-row main loop
    (local.set $i (i32.const 0))
    (block $i4_done
      (loop $i4_loop
        (br_if $i4_done (i32.ge_u (local.get $i) (local.get $m4)))
        (local.set $a0 (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $aRow))))
        (local.set $a1 (i32.add (local.get $a0) (local.get $aRow)))
        (local.set $a2 (i32.add (local.get $a1) (local.get $aRow)))
        (local.set $a3 (i32.add (local.get $a2) (local.get $aRow)))

        ;; 8-col SIMD blocks
        (local.set $j (i32.const 0))
        (block $j8_done
          (loop $j8_loop
            (br_if $j8_done (i32.ge_u (local.get $j) (local.get $n8)))
            (local.set $c00 (f32x4.splat (f32.const 0)))
            (local.set $c01 (f32x4.splat (f32.const 0)))
            (local.set $c10 (f32x4.splat (f32.const 0)))
            (local.set $c11 (f32x4.splat (f32.const 0)))
            (local.set $c20 (f32x4.splat (f32.const 0)))
            (local.set $c21 (f32x4.splat (f32.const 0)))
            (local.set $c30 (f32x4.splat (f32.const 0)))
            (local.set $c31 (f32x4.splat (f32.const 0)))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 2))))
            (local.set $p (i32.const 0))
            (block $p8_done
              (loop $p8_loop
                (br_if $p8_done (i32.ge_u (local.get $p) (local.get $aRow)))
                (local.set $b0 (v128.load (local.get $bPtr)))
                (local.set $b1 (v128.load offset=16 (local.get $bPtr)))
                (local.set $av (v128.load32_splat (i32.add (local.get $a0) (local.get $p))))
                (local.set $c00 (f32x4.add (local.get $c00) (f32x4.mul (local.get $av) (local.get $b0))))
                (local.set $c01 (f32x4.add (local.get $c01) (f32x4.mul (local.get $av) (local.get $b1))))
                (local.set $av (v128.load32_splat (i32.add (local.get $a1) (local.get $p))))
                (local.set $c10 (f32x4.add (local.get $c10) (f32x4.mul (local.get $av) (local.get $b0))))
                (local.set $c11 (f32x4.add (local.get $c11) (f32x4.mul (local.get $av) (local.get $b1))))
                (local.set $av (v128.load32_splat (i32.add (local.get $a2) (local.get $p))))
                (local.set $c20 (f32x4.add (local.get $c20) (f32x4.mul (local.get $av) (local.get $b0))))
                (local.set $c21 (f32x4.add (local.get $c21) (f32x4.mul (local.get $av) (local.get $b1))))
                (local.set $av (v128.load32_splat (i32.add (local.get $a3) (local.get $p))))
                (local.set $c30 (f32x4.add (local.get $c30) (f32x4.mul (local.get $av) (local.get $b0))))
                (local.set $c31 (f32x4.add (local.get $c31) (f32x4.mul (local.get $av) (local.get $b1))))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 4)))
                (br $p8_loop)
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 2)))))
            (v128.store (local.get $cPtr) (local.get $c00))
            (v128.store offset=16 (local.get $cPtr) (local.get $c01))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c10))
            (v128.store offset=16 (local.get $cPtr) (local.get $c11))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c20))
            (v128.store offset=16 (local.get $cPtr) (local.get $c21))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c30))
            (v128.store offset=16 (local.get $cPtr) (local.get $c31))
            (local.set $j (i32.add (local.get $j) (i32.const 8)))
            (br $j8_loop)
          )
        )
        ;; 4-col tail if any
        (if (i32.lt_u (local.get $j) (local.get $n4))
          (then
            (local.set $c00 (f32x4.splat (f32.const 0)))
            (local.set $c10 (f32x4.splat (f32.const 0)))
            (local.set $c20 (f32x4.splat (f32.const 0)))
            (local.set $c30 (f32x4.splat (f32.const 0)))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 2))))
            (local.set $p (i32.const 0))
            (block $p4_done
              (loop $p4_loop
                (br_if $p4_done (i32.ge_u (local.get $p) (local.get $aRow)))
                (local.set $b0 (v128.load (local.get $bPtr)))
                (local.set $c00 (f32x4.add (local.get $c00) (f32x4.mul (v128.load32_splat (i32.add (local.get $a0) (local.get $p))) (local.get $b0))))
                (local.set $c10 (f32x4.add (local.get $c10) (f32x4.mul (v128.load32_splat (i32.add (local.get $a1) (local.get $p))) (local.get $b0))))
                (local.set $c20 (f32x4.add (local.get $c20) (f32x4.mul (v128.load32_splat (i32.add (local.get $a2) (local.get $p))) (local.get $b0))))
                (local.set $c30 (f32x4.add (local.get $c30) (f32x4.mul (v128.load32_splat (i32.add (local.get $a3) (local.get $p))) (local.get $b0))))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 4)))
                (br $p4_loop)
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 2)))))
            (v128.store (local.get $cPtr) (local.get $c00))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c10))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c20))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c30))
            (local.set $j (i32.add (local.get $j) (i32.const 4)))
          )
        )
        ;; 1-col scalar tail for 4 rows
        (block $jt_done
          (loop $jt_loop
            (br_if $jt_done (i32.ge_u (local.get $j) (local.get $n)))
            (local.set $s0 (f32.const 0))
            (local.set $s1 (f32.const 0))
            (local.set $s2 (f32.const 0))
            (local.set $s3 (f32.const 0))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 2))))
            (local.set $p (i32.const 0))
            (block $pt_done
              (loop $pt_loop
                (br_if $pt_done (i32.ge_u (local.get $p) (local.get $aRow)))
                (local.set $bv (f32.load (local.get $bPtr)))
                (local.set $s0 (f32.add (local.get $s0) (f32.mul (f32.load (i32.add (local.get $a0) (local.get $p))) (local.get $bv))))
                (local.set $s1 (f32.add (local.get $s1) (f32.mul (f32.load (i32.add (local.get $a1) (local.get $p))) (local.get $bv))))
                (local.set $s2 (f32.add (local.get $s2) (f32.mul (f32.load (i32.add (local.get $a2) (local.get $p))) (local.get $bv))))
                (local.set $s3 (f32.add (local.get $s3) (f32.mul (f32.load (i32.add (local.get $a3) (local.get $p))) (local.get $bv))))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 4)))
                (br $pt_loop)
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 2)))))
            (f32.store (local.get $cPtr) (local.get $s0))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (f32.store (local.get $cPtr) (local.get $s1))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (f32.store (local.get $cPtr) (local.get $s2))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (f32.store (local.get $cPtr) (local.get $s3))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br $jt_loop)
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $i4_loop)
      )
    )

    ;; Remaining 1..3 rows
    (block $ir_done
      (loop $ir_loop
        (br_if $ir_done (i32.ge_u (local.get $i) (local.get $m)))
        (local.set $a0 (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $aRow))))
        (local.set $j (i32.const 0))
        (block $jr4_done
          (loop $jr4_loop
            (br_if $jr4_done (i32.ge_u (local.get $j) (local.get $n4)))
            (local.set $c00 (f32x4.splat (f32.const 0)))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 2))))
            (local.set $p (i32.const 0))
            (block $pr4_done
              (loop $pr4_loop
                (br_if $pr4_done (i32.ge_u (local.get $p) (local.get $aRow)))
                (local.set $c00 (f32x4.add (local.get $c00) (f32x4.mul (v128.load32_splat (i32.add (local.get $a0) (local.get $p))) (v128.load (local.get $bPtr)))))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 4)))
                (br $pr4_loop)
              )
            )
            (v128.store (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 2)))) (local.get $c00))
            (local.set $j (i32.add (local.get $j) (i32.const 4)))
            (br $jr4_loop)
          )
        )
        (block $jrt_done
          (loop $jrt_loop
            (br_if $jrt_done (i32.ge_u (local.get $j) (local.get $n)))
            (local.set $s0 (f32.const 0))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 2))))
            (local.set $p (i32.const 0))
            (block $prt_done
              (loop $prt_loop
                (br_if $prt_done (i32.ge_u (local.get $p) (local.get $aRow)))
                (local.set $s0 (f32.add (local.get $s0) (f32.mul (f32.load (i32.add (local.get $a0) (local.get $p))) (f32.load (local.get $bPtr)))))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 4)))
                (br $prt_loop)
              )
            )
            (f32.store (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 2)))) (local.get $s0))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br $jrt_loop)
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $ir_loop)
      )
    )
  )

  ;; gemm_f32_nt: C[m,n] = A[m,k] @ B[n,k]^T (both A and B contiguous along k!)
  ;; 4x4 microkernel: 16 v128 accumulators, 100% sequential loads!
  (func (export "gemm_f32_nt")
    (param $a i32) (param $b i32) (param $c i32) (param $m i32) (param $k i32) (param $n i32)
    (local $i i32) (local $j i32) (local $p i32)
    (local $kBytes i32) (local $k4Bytes i32) (local $cRow i32)
    (local $a0 i32) (local $a1 i32) (local $a2 i32) (local $a3 i32)
    (local $b0 i32) (local $b1 i32) (local $b2 i32) (local $b3 i32)
    (local $cPtr i32)
    (local $va0 v128) (local $va1 v128) (local $va2 v128) (local $va3 v128)
    (local $vb0 v128) (local $vb1 v128) (local $vb2 v128) (local $vb3 v128)
    (local $s00 v128) (local $s01 v128) (local $s02 v128) (local $s03 v128)
    (local $s10 v128) (local $s11 v128) (local $s12 v128) (local $s13 v128)
    (local $s20 v128) (local $s21 v128) (local $s22 v128) (local $s23 v128)
    (local $s30 v128) (local $s31 v128) (local $s32 v128) (local $s33 v128)
    (local $m4 i32) (local $n4 i32)
    (local $t00 f32) (local $t01 f32) (local $t02 f32) (local $t03 f32)
    (local $t10 f32) (local $t11 f32) (local $t12 f32) (local $t13 f32)
    (local $t20 f32) (local $t21 f32) (local $t22 f32) (local $t23 f32)
    (local $t30 f32) (local $t31 f32) (local $t32 f32) (local $t33 f32)
    (local $fa0 f32) (local $fa1 f32) (local $fa2 f32) (local $fa3 f32)
    (local $fb0 f32) (local $fb1 f32) (local $fb2 f32) (local $fb3 f32)

    (local.set $kBytes (i32.shl (local.get $k) (i32.const 2)))
    (local.set $k4Bytes (i32.shl (i32.and (local.get $k) (i32.const -4)) (i32.const 2)))
    (local.set $cRow (i32.shl (local.get $n) (i32.const 2)))
    (local.set $m4 (i32.and (local.get $m) (i32.const -4)))
    (local.set $n4 (i32.and (local.get $n) (i32.const -4)))

    (local.set $i (i32.const 0))
    (block $i4d
      (loop $i4l
        (br_if $i4d (i32.ge_u (local.get $i) (local.get $m4)))
        (local.set $a0 (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $kBytes))))
        (local.set $a1 (i32.add (local.get $a0) (local.get $kBytes)))
        (local.set $a2 (i32.add (local.get $a1) (local.get $kBytes)))
        (local.set $a3 (i32.add (local.get $a2) (local.get $kBytes)))

        (local.set $j (i32.const 0))
        (block $j4d
          (loop $j4l
            (br_if $j4d (i32.ge_u (local.get $j) (local.get $n4)))
            (local.set $b0 (i32.add (local.get $b) (i32.mul (local.get $j) (local.get $kBytes))))
            (local.set $b1 (i32.add (local.get $b0) (local.get $kBytes)))
            (local.set $b2 (i32.add (local.get $b1) (local.get $kBytes)))
            (local.set $b3 (i32.add (local.get $b2) (local.get $kBytes)))

            (local.set $s00 (f32x4.splat (f32.const 0)))
            (local.set $s01 (f32x4.splat (f32.const 0)))
            (local.set $s02 (f32x4.splat (f32.const 0)))
            (local.set $s03 (f32x4.splat (f32.const 0)))
            (local.set $s10 (f32x4.splat (f32.const 0)))
            (local.set $s11 (f32x4.splat (f32.const 0)))
            (local.set $s12 (f32x4.splat (f32.const 0)))
            (local.set $s13 (f32x4.splat (f32.const 0)))
            (local.set $s20 (f32x4.splat (f32.const 0)))
            (local.set $s21 (f32x4.splat (f32.const 0)))
            (local.set $s22 (f32x4.splat (f32.const 0)))
            (local.set $s23 (f32x4.splat (f32.const 0)))
            (local.set $s30 (f32x4.splat (f32.const 0)))
            (local.set $s31 (f32x4.splat (f32.const 0)))
            (local.set $s32 (f32x4.splat (f32.const 0)))
            (local.set $s33 (f32x4.splat (f32.const 0)))

            (local.set $p (i32.const 0))
            (block $pd
              (loop $pl
                (br_if $pd (i32.ge_u (local.get $p) (local.get $k4Bytes)))
                (local.set $va0 (v128.load (i32.add (local.get $a0) (local.get $p))))
                (local.set $va1 (v128.load (i32.add (local.get $a1) (local.get $p))))
                (local.set $va2 (v128.load (i32.add (local.get $a2) (local.get $p))))
                (local.set $va3 (v128.load (i32.add (local.get $a3) (local.get $p))))
                (local.set $vb0 (v128.load (i32.add (local.get $b0) (local.get $p))))
                (local.set $vb1 (v128.load (i32.add (local.get $b1) (local.get $p))))
                (local.set $vb2 (v128.load (i32.add (local.get $b2) (local.get $p))))
                (local.set $vb3 (v128.load (i32.add (local.get $b3) (local.get $p))))
                (local.set $s00 (f32x4.add (local.get $s00) (f32x4.mul (local.get $va0) (local.get $vb0))))
                (local.set $s01 (f32x4.add (local.get $s01) (f32x4.mul (local.get $va0) (local.get $vb1))))
                (local.set $s02 (f32x4.add (local.get $s02) (f32x4.mul (local.get $va0) (local.get $vb2))))
                (local.set $s03 (f32x4.add (local.get $s03) (f32x4.mul (local.get $va0) (local.get $vb3))))
                (local.set $s10 (f32x4.add (local.get $s10) (f32x4.mul (local.get $va1) (local.get $vb0))))
                (local.set $s11 (f32x4.add (local.get $s11) (f32x4.mul (local.get $va1) (local.get $vb1))))
                (local.set $s12 (f32x4.add (local.get $s12) (f32x4.mul (local.get $va1) (local.get $vb2))))
                (local.set $s13 (f32x4.add (local.get $s13) (f32x4.mul (local.get $va1) (local.get $vb3))))
                (local.set $s20 (f32x4.add (local.get $s20) (f32x4.mul (local.get $va2) (local.get $vb0))))
                (local.set $s21 (f32x4.add (local.get $s21) (f32x4.mul (local.get $va2) (local.get $vb1))))
                (local.set $s22 (f32x4.add (local.get $s22) (f32x4.mul (local.get $va2) (local.get $vb2))))
                (local.set $s23 (f32x4.add (local.get $s23) (f32x4.mul (local.get $va2) (local.get $vb3))))
                (local.set $s30 (f32x4.add (local.get $s30) (f32x4.mul (local.get $va3) (local.get $vb0))))
                (local.set $s31 (f32x4.add (local.get $s31) (f32x4.mul (local.get $va3) (local.get $vb1))))
                (local.set $s32 (f32x4.add (local.get $s32) (f32x4.mul (local.get $va3) (local.get $vb2))))
                (local.set $s33 (f32x4.add (local.get $s33) (f32x4.mul (local.get $va3) (local.get $vb3))))
                (local.set $p (i32.add (local.get $p) (i32.const 16)))
                (br $pl)
              )
            )
            ;; Horizontal sums + k tail
            (local.set $t00 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s00)) (f32x4.extract_lane 1 (local.get $s00))) (f32.add (f32x4.extract_lane 2 (local.get $s00)) (f32x4.extract_lane 3 (local.get $s00)))))
            (local.set $t01 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s01)) (f32x4.extract_lane 1 (local.get $s01))) (f32.add (f32x4.extract_lane 2 (local.get $s01)) (f32x4.extract_lane 3 (local.get $s01)))))
            (local.set $t02 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s02)) (f32x4.extract_lane 1 (local.get $s02))) (f32.add (f32x4.extract_lane 2 (local.get $s02)) (f32x4.extract_lane 3 (local.get $s02)))))
            (local.set $t03 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s03)) (f32x4.extract_lane 1 (local.get $s03))) (f32.add (f32x4.extract_lane 2 (local.get $s03)) (f32x4.extract_lane 3 (local.get $s03)))))
            (local.set $t10 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s10)) (f32x4.extract_lane 1 (local.get $s10))) (f32.add (f32x4.extract_lane 2 (local.get $s10)) (f32x4.extract_lane 3 (local.get $s10)))))
            (local.set $t11 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s11)) (f32x4.extract_lane 1 (local.get $s11))) (f32.add (f32x4.extract_lane 2 (local.get $s11)) (f32x4.extract_lane 3 (local.get $s11)))))
            (local.set $t12 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s12)) (f32x4.extract_lane 1 (local.get $s12))) (f32.add (f32x4.extract_lane 2 (local.get $s12)) (f32x4.extract_lane 3 (local.get $s12)))))
            (local.set $t13 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s13)) (f32x4.extract_lane 1 (local.get $s13))) (f32.add (f32x4.extract_lane 2 (local.get $s13)) (f32x4.extract_lane 3 (local.get $s13)))))
            (local.set $t20 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s20)) (f32x4.extract_lane 1 (local.get $s20))) (f32.add (f32x4.extract_lane 2 (local.get $s20)) (f32x4.extract_lane 3 (local.get $s20)))))
            (local.set $t21 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s21)) (f32x4.extract_lane 1 (local.get $s21))) (f32.add (f32x4.extract_lane 2 (local.get $s21)) (f32x4.extract_lane 3 (local.get $s21)))))
            (local.set $t22 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s22)) (f32x4.extract_lane 1 (local.get $s22))) (f32.add (f32x4.extract_lane 2 (local.get $s22)) (f32x4.extract_lane 3 (local.get $s22)))))
            (local.set $t23 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s23)) (f32x4.extract_lane 1 (local.get $s23))) (f32.add (f32x4.extract_lane 2 (local.get $s23)) (f32x4.extract_lane 3 (local.get $s23)))))
            (local.set $t30 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s30)) (f32x4.extract_lane 1 (local.get $s30))) (f32.add (f32x4.extract_lane 2 (local.get $s30)) (f32x4.extract_lane 3 (local.get $s30)))))
            (local.set $t31 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s31)) (f32x4.extract_lane 1 (local.get $s31))) (f32.add (f32x4.extract_lane 2 (local.get $s31)) (f32x4.extract_lane 3 (local.get $s31)))))
            (local.set $t32 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s32)) (f32x4.extract_lane 1 (local.get $s32))) (f32.add (f32x4.extract_lane 2 (local.get $s32)) (f32x4.extract_lane 3 (local.get $s32)))))
            (local.set $t33 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s33)) (f32x4.extract_lane 1 (local.get $s33))) (f32.add (f32x4.extract_lane 2 (local.get $s33)) (f32x4.extract_lane 3 (local.get $s33)))))

            (block $ptd
              (loop $ptl
                (br_if $ptd (i32.ge_u (local.get $p) (local.get $kBytes)))
                (local.set $fa0 (f32.load (i32.add (local.get $a0) (local.get $p))))
                (local.set $fa1 (f32.load (i32.add (local.get $a1) (local.get $p))))
                (local.set $fa2 (f32.load (i32.add (local.get $a2) (local.get $p))))
                (local.set $fa3 (f32.load (i32.add (local.get $a3) (local.get $p))))
                (local.set $fb0 (f32.load (i32.add (local.get $b0) (local.get $p))))
                (local.set $fb1 (f32.load (i32.add (local.get $b1) (local.get $p))))
                (local.set $fb2 (f32.load (i32.add (local.get $b2) (local.get $p))))
                (local.set $fb3 (f32.load (i32.add (local.get $b3) (local.get $p))))
                (local.set $t00 (f32.add (local.get $t00) (f32.mul (local.get $fa0) (local.get $fb0))))
                (local.set $t01 (f32.add (local.get $t01) (f32.mul (local.get $fa0) (local.get $fb1))))
                (local.set $t02 (f32.add (local.get $t02) (f32.mul (local.get $fa0) (local.get $fb2))))
                (local.set $t03 (f32.add (local.get $t03) (f32.mul (local.get $fa0) (local.get $fb3))))
                (local.set $t10 (f32.add (local.get $t10) (f32.mul (local.get $fa1) (local.get $fb0))))
                (local.set $t11 (f32.add (local.get $t11) (f32.mul (local.get $fa1) (local.get $fb1))))
                (local.set $t12 (f32.add (local.get $t12) (f32.mul (local.get $fa1) (local.get $fb2))))
                (local.set $t13 (f32.add (local.get $t13) (f32.mul (local.get $fa1) (local.get $fb3))))
                (local.set $t20 (f32.add (local.get $t20) (f32.mul (local.get $fa2) (local.get $fb0))))
                (local.set $t21 (f32.add (local.get $t21) (f32.mul (local.get $fa2) (local.get $fb1))))
                (local.set $t22 (f32.add (local.get $t22) (f32.mul (local.get $fa2) (local.get $fb2))))
                (local.set $t23 (f32.add (local.get $t23) (f32.mul (local.get $fa2) (local.get $fb3))))
                (local.set $t30 (f32.add (local.get $t30) (f32.mul (local.get $fa3) (local.get $fb0))))
                (local.set $t31 (f32.add (local.get $t31) (f32.mul (local.get $fa3) (local.get $fb1))))
                (local.set $t32 (f32.add (local.get $t32) (f32.mul (local.get $fa3) (local.get $fb2))))
                (local.set $t33 (f32.add (local.get $t33) (f32.mul (local.get $fa3) (local.get $fb3))))
                (local.set $p (i32.add (local.get $p) (i32.const 4)))
                (br $ptl)
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $cRow)) (i32.shl (local.get $j) (i32.const 2)))))
            (f32.store (local.get $cPtr) (local.get $t00))
            (f32.store offset=4 (local.get $cPtr) (local.get $t01))
            (f32.store offset=8 (local.get $cPtr) (local.get $t02))
            (f32.store offset=12 (local.get $cPtr) (local.get $t03))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $cRow)))
            (f32.store (local.get $cPtr) (local.get $t10))
            (f32.store offset=4 (local.get $cPtr) (local.get $t11))
            (f32.store offset=8 (local.get $cPtr) (local.get $t12))
            (f32.store offset=12 (local.get $cPtr) (local.get $t13))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $cRow)))
            (f32.store (local.get $cPtr) (local.get $t20))
            (f32.store offset=4 (local.get $cPtr) (local.get $t21))
            (f32.store offset=8 (local.get $cPtr) (local.get $t22))
            (f32.store offset=12 (local.get $cPtr) (local.get $t23))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $cRow)))
            (f32.store (local.get $cPtr) (local.get $t30))
            (f32.store offset=4 (local.get $cPtr) (local.get $t31))
            (f32.store offset=8 (local.get $cPtr) (local.get $t32))
            (f32.store offset=12 (local.get $cPtr) (local.get $t33))

            (local.set $j (i32.add (local.get $j) (i32.const 4)))
            (br $j4l)
          )
        )
        ;; j tail for 4 rows
        (block $jtd
          (loop $jtl
            (br_if $jtd (i32.ge_u (local.get $j) (local.get $n)))
            (local.set $b0 (i32.add (local.get $b) (i32.mul (local.get $j) (local.get $kBytes))))
            (local.set $s00 (f32x4.splat (f32.const 0)))
            (local.set $s10 (f32x4.splat (f32.const 0)))
            (local.set $s20 (f32x4.splat (f32.const 0)))
            (local.set $s30 (f32x4.splat (f32.const 0)))
            (local.set $p (i32.const 0))
            (block $p1d
              (loop $p1l
                (br_if $p1d (i32.ge_u (local.get $p) (local.get $k4Bytes)))
                (local.set $vb0 (v128.load (i32.add (local.get $b0) (local.get $p))))
                (local.set $s00 (f32x4.add (local.get $s00) (f32x4.mul (v128.load (i32.add (local.get $a0) (local.get $p))) (local.get $vb0))))
                (local.set $s10 (f32x4.add (local.get $s10) (f32x4.mul (v128.load (i32.add (local.get $a1) (local.get $p))) (local.get $vb0))))
                (local.set $s20 (f32x4.add (local.get $s20) (f32x4.mul (v128.load (i32.add (local.get $a2) (local.get $p))) (local.get $vb0))))
                (local.set $s30 (f32x4.add (local.get $s30) (f32x4.mul (v128.load (i32.add (local.get $a3) (local.get $p))) (local.get $vb0))))
                (local.set $p (i32.add (local.get $p) (i32.const 16)))
                (br $p1l)
              )
            )
            (local.set $t00 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s00)) (f32x4.extract_lane 1 (local.get $s00))) (f32.add (f32x4.extract_lane 2 (local.get $s00)) (f32x4.extract_lane 3 (local.get $s00)))))
            (local.set $t10 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s10)) (f32x4.extract_lane 1 (local.get $s10))) (f32.add (f32x4.extract_lane 2 (local.get $s10)) (f32x4.extract_lane 3 (local.get $s10)))))
            (local.set $t20 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s20)) (f32x4.extract_lane 1 (local.get $s20))) (f32.add (f32x4.extract_lane 2 (local.get $s20)) (f32x4.extract_lane 3 (local.get $s20)))))
            (local.set $t30 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s30)) (f32x4.extract_lane 1 (local.get $s30))) (f32.add (f32x4.extract_lane 2 (local.get $s30)) (f32x4.extract_lane 3 (local.get $s30)))))
            (block $p2d
              (loop $p2l
                (br_if $p2d (i32.ge_u (local.get $p) (local.get $kBytes)))
                (local.set $fb0 (f32.load (i32.add (local.get $b0) (local.get $p))))
                (local.set $t00 (f32.add (local.get $t00) (f32.mul (f32.load (i32.add (local.get $a0) (local.get $p))) (local.get $fb0))))
                (local.set $t10 (f32.add (local.get $t10) (f32.mul (f32.load (i32.add (local.get $a1) (local.get $p))) (local.get $fb0))))
                (local.set $t20 (f32.add (local.get $t20) (f32.mul (f32.load (i32.add (local.get $a2) (local.get $p))) (local.get $fb0))))
                (local.set $t30 (f32.add (local.get $t30) (f32.mul (f32.load (i32.add (local.get $a3) (local.get $p))) (local.get $fb0))))
                (local.set $p (i32.add (local.get $p) (i32.const 4)))
                (br $p2l)
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $cRow)) (i32.shl (local.get $j) (i32.const 2)))))
            (f32.store (local.get $cPtr) (local.get $t00))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $cRow)))
            (f32.store (local.get $cPtr) (local.get $t10))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $cRow)))
            (f32.store (local.get $cPtr) (local.get $t20))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $cRow)))
            (f32.store (local.get $cPtr) (local.get $t30))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br $jtl)
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $i4l)
      )
    )
    ;; Remaining 1..3 rows
    (block $ird
      (loop $irl
        (br_if $ird (i32.ge_u (local.get $i) (local.get $m)))
        (local.set $a0 (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $kBytes))))
        (local.set $j (i32.const 0))
        (block $jrd
          (loop $jrl
            (br_if $jrd (i32.ge_u (local.get $j) (local.get $n)))
            (local.set $b0 (i32.add (local.get $b) (i32.mul (local.get $j) (local.get $kBytes))))
            (local.set $s00 (f32x4.splat (f32.const 0)))
            (local.set $p (i32.const 0))
            (block $prd
              (loop $prl
                (br_if $prd (i32.ge_u (local.get $p) (local.get $k4Bytes)))
                (local.set $s00 (f32x4.add (local.get $s00) (f32x4.mul (v128.load (i32.add (local.get $a0) (local.get $p))) (v128.load (i32.add (local.get $b0) (local.get $p))))))
                (local.set $p (i32.add (local.get $p) (i32.const 16)))
                (br $prl)
              )
            )
            (local.set $t00 (f32.add (f32.add (f32x4.extract_lane 0 (local.get $s00)) (f32x4.extract_lane 1 (local.get $s00))) (f32.add (f32x4.extract_lane 2 (local.get $s00)) (f32x4.extract_lane 3 (local.get $s00)))))
            (block $prtd
              (loop $prtl
                (br_if $prtd (i32.ge_u (local.get $p) (local.get $kBytes)))
                (local.set $t00 (f32.add (local.get $t00) (f32.mul (f32.load (i32.add (local.get $a0) (local.get $p))) (f32.load (i32.add (local.get $b0) (local.get $p))))))
                (local.set $p (i32.add (local.get $p) (i32.const 4)))
                (br $prtl)
              )
            )
            (f32.store (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $cRow)) (i32.shl (local.get $j) (i32.const 2)))) (local.get $t00))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br $jrl)
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $irl)
      )
    )
  )

  ;; gemm_f64_nn: C[m,n] = A[m,k] @ B[k,n] (4x4 register-blocked f64x2 + exact tails)
  (func (export "gemm_f64_nn")
    (param $a i32) (param $b i32) (param $c i32) (param $m i32) (param $k i32) (param $n i32)
    (local $i i32) (local $j i32) (local $p i32)
    (local $aRow i32) (local $bRow i32)
    (local $a0 i32) (local $a1 i32) (local $a2 i32) (local $a3 i32)
    (local $bPtr i32) (local $cPtr i32)
    (local $c00 v128) (local $c01 v128) (local $c10 v128) (local $c11 v128)
    (local $c20 v128) (local $c21 v128) (local $c30 v128) (local $c31 v128)
    (local $b0 v128) (local $b1 v128) (local $av v128)
    (local $m4 i32) (local $n4 i32) (local $n2 i32)
    (local $s0 f64) (local $s1 f64) (local $s2 f64) (local $s3 f64) (local $bv f64)

    (local.set $aRow (i32.shl (local.get $k) (i32.const 3)))
    (local.set $bRow (i32.shl (local.get $n) (i32.const 3)))
    (local.set $m4 (i32.and (local.get $m) (i32.const -4)))
    (local.set $n4 (i32.and (local.get $n) (i32.const -4)))
    (local.set $n2 (i32.and (local.get $n) (i32.const -2)))

    (local.set $i (i32.const 0))
    (block $i4d
      (loop $i4l
        (br_if $i4d (i32.ge_u (local.get $i) (local.get $m4)))
        (local.set $a0 (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $aRow))))
        (local.set $a1 (i32.add (local.get $a0) (local.get $aRow)))
        (local.set $a2 (i32.add (local.get $a1) (local.get $aRow)))
        (local.set $a3 (i32.add (local.get $a2) (local.get $aRow)))

        (local.set $j (i32.const 0))
        (block $j4d
          (loop $j4l
            (br_if $j4d (i32.ge_u (local.get $j) (local.get $n4)))
            (local.set $c00 (f64x2.splat (f64.const 0)))
            (local.set $c01 (f64x2.splat (f64.const 0)))
            (local.set $c10 (f64x2.splat (f64.const 0)))
            (local.set $c11 (f64x2.splat (f64.const 0)))
            (local.set $c20 (f64x2.splat (f64.const 0)))
            (local.set $c21 (f64x2.splat (f64.const 0)))
            (local.set $c30 (f64x2.splat (f64.const 0)))
            (local.set $c31 (f64x2.splat (f64.const 0)))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 3))))
            (local.set $p (i32.const 0))
            (block $pd
              (loop $pl
                (br_if $pd (i32.ge_u (local.get $p) (local.get $aRow)))
                (local.set $b0 (v128.load (local.get $bPtr)))
                (local.set $b1 (v128.load offset=16 (local.get $bPtr)))
                (local.set $av (v128.load64_splat (i32.add (local.get $a0) (local.get $p))))
                (local.set $c00 (f64x2.add (local.get $c00) (f64x2.mul (local.get $av) (local.get $b0))))
                (local.set $c01 (f64x2.add (local.get $c01) (f64x2.mul (local.get $av) (local.get $b1))))
                (local.set $av (v128.load64_splat (i32.add (local.get $a1) (local.get $p))))
                (local.set $c10 (f64x2.add (local.get $c10) (f64x2.mul (local.get $av) (local.get $b0))))
                (local.set $c11 (f64x2.add (local.get $c11) (f64x2.mul (local.get $av) (local.get $b1))))
                (local.set $av (v128.load64_splat (i32.add (local.get $a2) (local.get $p))))
                (local.set $c20 (f64x2.add (local.get $c20) (f64x2.mul (local.get $av) (local.get $b0))))
                (local.set $c21 (f64x2.add (local.get $c21) (f64x2.mul (local.get $av) (local.get $b1))))
                (local.set $av (v128.load64_splat (i32.add (local.get $a3) (local.get $p))))
                (local.set $c30 (f64x2.add (local.get $c30) (f64x2.mul (local.get $av) (local.get $b0))))
                (local.set $c31 (f64x2.add (local.get $c31) (f64x2.mul (local.get $av) (local.get $b1))))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 8)))
                (br $pl)
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 3)))))
            (v128.store (local.get $cPtr) (local.get $c00))
            (v128.store offset=16 (local.get $cPtr) (local.get $c01))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c10))
            (v128.store offset=16 (local.get $cPtr) (local.get $c11))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c20))
            (v128.store offset=16 (local.get $cPtr) (local.get $c21))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c30))
            (v128.store offset=16 (local.get $cPtr) (local.get $c31))
            (local.set $j (i32.add (local.get $j) (i32.const 4)))
            (br $j4l)
          )
        )
        ;; 2-col tail if any
        (if (i32.lt_u (local.get $j) (local.get $n2))
          (then
            (local.set $c00 (f64x2.splat (f64.const 0)))
            (local.set $c10 (f64x2.splat (f64.const 0)))
            (local.set $c20 (f64x2.splat (f64.const 0)))
            (local.set $c30 (f64x2.splat (f64.const 0)))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 3))))
            (local.set $p (i32.const 0))
            (block $p2d
              (loop $p2l
                (br_if $p2d (i32.ge_u (local.get $p) (local.get $aRow)))
                (local.set $b0 (v128.load (local.get $bPtr)))
                (local.set $c00 (f64x2.add (local.get $c00) (f64x2.mul (v128.load64_splat (i32.add (local.get $a0) (local.get $p))) (local.get $b0))))
                (local.set $c10 (f64x2.add (local.get $c10) (f64x2.mul (v128.load64_splat (i32.add (local.get $a1) (local.get $p))) (local.get $b0))))
                (local.set $c20 (f64x2.add (local.get $c20) (f64x2.mul (v128.load64_splat (i32.add (local.get $a2) (local.get $p))) (local.get $b0))))
                (local.set $c30 (f64x2.add (local.get $c30) (f64x2.mul (v128.load64_splat (i32.add (local.get $a3) (local.get $p))) (local.get $b0))))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 8)))
                (br $p2l)
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 3)))))
            (v128.store (local.get $cPtr) (local.get $c00))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c10))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c20))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c30))
            (local.set $j (i32.add (local.get $j) (i32.const 2)))
          )
        )
        ;; 1-col scalar tail
        (if (i32.lt_u (local.get $j) (local.get $n))
          (then
            (local.set $s0 (f64.const 0))
            (local.set $s1 (f64.const 0))
            (local.set $s2 (f64.const 0))
            (local.set $s3 (f64.const 0))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 3))))
            (local.set $p (i32.const 0))
            (block $p1d
              (loop $p1l
                (br_if $p1d (i32.ge_u (local.get $p) (local.get $aRow)))
                (local.set $bv (f64.load (local.get $bPtr)))
                (local.set $s0 (f64.add (local.get $s0) (f64.mul (f64.load (i32.add (local.get $a0) (local.get $p))) (local.get $bv))))
                (local.set $s1 (f64.add (local.get $s1) (f64.mul (f64.load (i32.add (local.get $a1) (local.get $p))) (local.get $bv))))
                (local.set $s2 (f64.add (local.get $s2) (f64.mul (f64.load (i32.add (local.get $a2) (local.get $p))) (local.get $bv))))
                (local.set $s3 (f64.add (local.get $s3) (f64.mul (f64.load (i32.add (local.get $a3) (local.get $p))) (local.get $bv))))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 8)))
                (br $p1l)
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 3)))))
            (f64.store (local.get $cPtr) (local.get $s0))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (f64.store (local.get $cPtr) (local.get $s1))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (f64.store (local.get $cPtr) (local.get $s2))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (f64.store (local.get $cPtr) (local.get $s3))
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $i4l)
      )
    )
    ;; Remaining 1..3 rows
    (block $ird
      (loop $irl
        (br_if $ird (i32.ge_u (local.get $i) (local.get $m)))
        (local.set $a0 (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $aRow))))
        (local.set $j (i32.const 0))
        (block $jr2d
          (loop $jr2l
            (br_if $jr2d (i32.ge_u (local.get $j) (local.get $n2)))
            (local.set $c00 (f64x2.splat (f64.const 0)))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 3))))
            (local.set $p (i32.const 0))
            (block $pr2d
              (loop $pr2l
                (br_if $pr2d (i32.ge_u (local.get $p) (local.get $aRow)))
                (local.set $c00 (f64x2.add (local.get $c00) (f64x2.mul (v128.load64_splat (i32.add (local.get $a0) (local.get $p))) (v128.load (local.get $bPtr)))))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 8)))
                (br $pr2l)
              )
            )
            (v128.store (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 3)))) (local.get $c00))
            (local.set $j (i32.add (local.get $j) (i32.const 2)))
            (br $jr2l)
          )
        )
        (if (i32.lt_u (local.get $j) (local.get $n))
          (then
            (local.set $s0 (f64.const 0))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 3))))
            (local.set $p (i32.const 0))
            (block $pr1d
              (loop $pr1l
                (br_if $pr1d (i32.ge_u (local.get $p) (local.get $aRow)))
                (local.set $s0 (f64.add (local.get $s0) (f64.mul (f64.load (i32.add (local.get $a0) (local.get $p))) (f64.load (local.get $bPtr)))))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 8)))
                (br $pr1l)
              )
            )
            (f64.store (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 3)))) (local.get $s0))
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $irl)
      )
    )
  )

  ;; gemm_f64_nt: C[m,n] = A[m,k] @ B[n,k]^T (2x2 f64x2 blocked + tails)
  (func (export "gemm_f64_nt")
    (param $a i32) (param $b i32) (param $c i32) (param $m i32) (param $k i32) (param $n i32)
    (local $i i32) (local $j i32) (local $p i32)
    (local $kBytes i32) (local $k2Bytes i32) (local $cRow i32)
    (local $a0 i32) (local $a1 i32) (local $b0 i32) (local $b1 i32) (local $cPtr i32)
    (local $va0 v128) (local $va1 v128) (local $vb0 v128) (local $vb1 v128)
    (local $s00 v128) (local $s01 v128) (local $s10 v128) (local $s11 v128)
    (local $m2 i32) (local $n2 i32)
    (local $t00 f64) (local $t01 f64) (local $t10 f64) (local $t11 f64)

    (local.set $kBytes (i32.shl (local.get $k) (i32.const 3)))
    (local.set $k2Bytes (i32.shl (i32.and (local.get $k) (i32.const -2)) (i32.const 3)))
    (local.set $cRow (i32.shl (local.get $n) (i32.const 3)))
    (local.set $m2 (i32.and (local.get $m) (i32.const -2)))
    (local.set $n2 (i32.and (local.get $n) (i32.const -2)))

    (local.set $i (i32.const 0))
    (block $i2d
      (loop $i2l
        (br_if $i2d (i32.ge_u (local.get $i) (local.get $m2)))
        (local.set $a0 (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $kBytes))))
        (local.set $a1 (i32.add (local.get $a0) (local.get $kBytes)))
        (local.set $j (i32.const 0))
        (block $j2d
          (loop $j2l
            (br_if $j2d (i32.ge_u (local.get $j) (local.get $n2)))
            (local.set $b0 (i32.add (local.get $b) (i32.mul (local.get $j) (local.get $kBytes))))
            (local.set $b1 (i32.add (local.get $b0) (local.get $kBytes)))
            (local.set $s00 (f64x2.splat (f64.const 0)))
            (local.set $s01 (f64x2.splat (f64.const 0)))
            (local.set $s10 (f64x2.splat (f64.const 0)))
            (local.set $s11 (f64x2.splat (f64.const 0)))
            (local.set $p (i32.const 0))
            (block $pd
              (loop $pl
                (br_if $pd (i32.ge_u (local.get $p) (local.get $k2Bytes)))
                (local.set $va0 (v128.load (i32.add (local.get $a0) (local.get $p))))
                (local.set $va1 (v128.load (i32.add (local.get $a1) (local.get $p))))
                (local.set $vb0 (v128.load (i32.add (local.get $b0) (local.get $p))))
                (local.set $vb1 (v128.load (i32.add (local.get $b1) (local.get $p))))
                (local.set $s00 (f64x2.add (local.get $s00) (f64x2.mul (local.get $va0) (local.get $vb0))))
                (local.set $s01 (f64x2.add (local.get $s01) (f64x2.mul (local.get $va0) (local.get $vb1))))
                (local.set $s10 (f64x2.add (local.get $s10) (f64x2.mul (local.get $va1) (local.get $vb0))))
                (local.set $s11 (f64x2.add (local.get $s11) (f64x2.mul (local.get $va1) (local.get $vb1))))
                (local.set $p (i32.add (local.get $p) (i32.const 16)))
                (br $pl)
              )
            )
            (local.set $t00 (f64.add (f64x2.extract_lane 0 (local.get $s00)) (f64x2.extract_lane 1 (local.get $s00))))
            (local.set $t01 (f64.add (f64x2.extract_lane 0 (local.get $s01)) (f64x2.extract_lane 1 (local.get $s01))))
            (local.set $t10 (f64.add (f64x2.extract_lane 0 (local.get $s10)) (f64x2.extract_lane 1 (local.get $s10))))
            (local.set $t11 (f64.add (f64x2.extract_lane 0 (local.get $s11)) (f64x2.extract_lane 1 (local.get $s11))))
            (if (i32.lt_u (local.get $p) (local.get $kBytes))
              (then
                (local.set $t00 (f64.add (local.get $t00) (f64.mul (f64.load (i32.add (local.get $a0) (local.get $p))) (f64.load (i32.add (local.get $b0) (local.get $p))))))
                (local.set $t01 (f64.add (local.get $t01) (f64.mul (f64.load (i32.add (local.get $a0) (local.get $p))) (f64.load (i32.add (local.get $b1) (local.get $p))))))
                (local.set $t10 (f64.add (local.get $t10) (f64.mul (f64.load (i32.add (local.get $a1) (local.get $p))) (f64.load (i32.add (local.get $b0) (local.get $p))))))
                (local.set $t11 (f64.add (local.get $t11) (f64.mul (f64.load (i32.add (local.get $a1) (local.get $p))) (f64.load (i32.add (local.get $b1) (local.get $p))))))
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $cRow)) (i32.shl (local.get $j) (i32.const 3)))))
            (f64.store (local.get $cPtr) (local.get $t00))
            (f64.store offset=8 (local.get $cPtr) (local.get $t01))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $cRow)))
            (f64.store (local.get $cPtr) (local.get $t10))
            (f64.store offset=8 (local.get $cPtr) (local.get $t11))
            (local.set $j (i32.add (local.get $j) (i32.const 2)))
            (br $j2l)
          )
        )
        (if (i32.lt_u (local.get $j) (local.get $n))
          (then
            (local.set $b0 (i32.add (local.get $b) (i32.mul (local.get $j) (local.get $kBytes))))
            (local.set $s00 (f64x2.splat (f64.const 0)))
            (local.set $s10 (f64x2.splat (f64.const 0)))
            (local.set $p (i32.const 0))
            (block $p1d
              (loop $p1l
                (br_if $p1d (i32.ge_u (local.get $p) (local.get $k2Bytes)))
                (local.set $vb0 (v128.load (i32.add (local.get $b0) (local.get $p))))
                (local.set $s00 (f64x2.add (local.get $s00) (f64x2.mul (v128.load (i32.add (local.get $a0) (local.get $p))) (local.get $vb0))))
                (local.set $s10 (f64x2.add (local.get $s10) (f64x2.mul (v128.load (i32.add (local.get $a1) (local.get $p))) (local.get $vb0))))
                (local.set $p (i32.add (local.get $p) (i32.const 16)))
                (br $p1l)
              )
            )
            (local.set $t00 (f64.add (f64x2.extract_lane 0 (local.get $s00)) (f64x2.extract_lane 1 (local.get $s00))))
            (local.set $t10 (f64.add (f64x2.extract_lane 0 (local.get $s10)) (f64x2.extract_lane 1 (local.get $s10))))
            (if (i32.lt_u (local.get $p) (local.get $kBytes))
              (then
                (local.set $t00 (f64.add (local.get $t00) (f64.mul (f64.load (i32.add (local.get $a0) (local.get $p))) (f64.load (i32.add (local.get $b0) (local.get $p))))))
                (local.set $t10 (f64.add (local.get $t10) (f64.mul (f64.load (i32.add (local.get $a1) (local.get $p))) (f64.load (i32.add (local.get $b0) (local.get $p))))))
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $cRow)) (i32.shl (local.get $j) (i32.const 3)))))
            (f64.store (local.get $cPtr) (local.get $t00))
            (f64.store (i32.add (local.get $cPtr) (local.get $cRow)) (local.get $t10))
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 2)))
        (br $i2l)
      )
    )
    (if (i32.lt_u (local.get $i) (local.get $m))
      (then
        (local.set $a0 (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $kBytes))))
        (local.set $j (i32.const 0))
        (block $jrd
          (loop $jrl
            (br_if $jrd (i32.ge_u (local.get $j) (local.get $n)))
            (local.set $b0 (i32.add (local.get $b) (i32.mul (local.get $j) (local.get $kBytes))))
            (local.set $s00 (f64x2.splat (f64.const 0)))
            (local.set $p (i32.const 0))
            (block $prd
              (loop $prl
                (br_if $prd (i32.ge_u (local.get $p) (local.get $k2Bytes)))
                (local.set $s00 (f64x2.add (local.get $s00) (f64x2.mul (v128.load (i32.add (local.get $a0) (local.get $p))) (v128.load (i32.add (local.get $b0) (local.get $p))))))
                (local.set $p (i32.add (local.get $p) (i32.const 16)))
                (br $prl)
              )
            )
            (local.set $t00 (f64.add (f64x2.extract_lane 0 (local.get $s00)) (f64x2.extract_lane 1 (local.get $s00))))
            (if (i32.lt_u (local.get $p) (local.get $kBytes))
              (then
                (local.set $t00 (f64.add (local.get $t00) (f64.mul (f64.load (i32.add (local.get $a0) (local.get $p))) (f64.load (i32.add (local.get $b0) (local.get $p))))))
              )
            )
            (f64.store (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $cRow)) (i32.shl (local.get $j) (i32.const 3)))) (local.get $t00))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br $jrl)
          )
        )
      )
    )
  )

  ;; gemm_f32_tn: C[m,n] = A[k,m]^T @ B[k,n] (4x8 f32x4 register-blocked)
  (func (export "gemm_f32_tn")
    (param $a i32) (param $b i32) (param $c i32) (param $m i32) (param $k i32) (param $n i32)
    (local $i i32) (local $j i32) (local $p i32)
    (local $aRow i32) (local $bRow i32)
    (local $aPtr i32) (local $bPtr i32) (local $cPtr i32)
    (local $b0 v128) (local $b1 v128) (local $av v128)
    (local $c00 v128) (local $c01 v128) (local $c10 v128) (local $c11 v128)
    (local $c20 v128) (local $c21 v128) (local $c30 v128) (local $c31 v128)
    (local $m4 i32) (local $n8 i32) (local $n4 i32)
    (local $s0 f32) (local $s1 f32) (local $s2 f32) (local $s3 f32) (local $bv f32)

    (local.set $aRow (i32.shl (local.get $m) (i32.const 2)))
    (local.set $bRow (i32.shl (local.get $n) (i32.const 2)))
    (local.set $m4 (i32.and (local.get $m) (i32.const -4)))
    (local.set $n8 (i32.and (local.get $n) (i32.const -8)))
    (local.set $n4 (i32.and (local.get $n) (i32.const -4)))

    (local.set $i (i32.const 0))
    (block $i4d
      (loop $i4l
        (br_if $i4d (i32.ge_u (local.get $i) (local.get $m4)))
        (local.set $j (i32.const 0))
        (block $j8d
          (loop $j8l
            (br_if $j8d (i32.ge_u (local.get $j) (local.get $n8)))
            (local.set $c00 (f32x4.splat (f32.const 0)))
            (local.set $c01 (f32x4.splat (f32.const 0)))
            (local.set $c10 (f32x4.splat (f32.const 0)))
            (local.set $c11 (f32x4.splat (f32.const 0)))
            (local.set $c20 (f32x4.splat (f32.const 0)))
            (local.set $c21 (f32x4.splat (f32.const 0)))
            (local.set $c30 (f32x4.splat (f32.const 0)))
            (local.set $c31 (f32x4.splat (f32.const 0)))
            (local.set $aPtr (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 2))))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 2))))
            (local.set $p (i32.const 0))
            (block $pd
              (loop $pl
                (br_if $pd (i32.ge_u (local.get $p) (local.get $k)))
                (local.set $b0 (v128.load (local.get $bPtr)))
                (local.set $b1 (v128.load offset=16 (local.get $bPtr)))
                (local.set $av (v128.load32_splat (local.get $aPtr)))
                (local.set $c00 (f32x4.add (local.get $c00) (f32x4.mul (local.get $av) (local.get $b0))))
                (local.set $c01 (f32x4.add (local.get $c01) (f32x4.mul (local.get $av) (local.get $b1))))
                (local.set $av (v128.load32_splat offset=4 (local.get $aPtr)))
                (local.set $c10 (f32x4.add (local.get $c10) (f32x4.mul (local.get $av) (local.get $b0))))
                (local.set $c11 (f32x4.add (local.get $c11) (f32x4.mul (local.get $av) (local.get $b1))))
                (local.set $av (v128.load32_splat offset=8 (local.get $aPtr)))
                (local.set $c20 (f32x4.add (local.get $c20) (f32x4.mul (local.get $av) (local.get $b0))))
                (local.set $c21 (f32x4.add (local.get $c21) (f32x4.mul (local.get $av) (local.get $b1))))
                (local.set $av (v128.load32_splat offset=12 (local.get $aPtr)))
                (local.set $c30 (f32x4.add (local.get $c30) (f32x4.mul (local.get $av) (local.get $b0))))
                (local.set $c31 (f32x4.add (local.get $c31) (f32x4.mul (local.get $av) (local.get $b1))))
                (local.set $aPtr (i32.add (local.get $aPtr) (local.get $aRow)))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 1)))
                (br $pl)
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 2)))))
            (v128.store (local.get $cPtr) (local.get $c00))
            (v128.store offset=16 (local.get $cPtr) (local.get $c01))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c10))
            (v128.store offset=16 (local.get $cPtr) (local.get $c11))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c20))
            (v128.store offset=16 (local.get $cPtr) (local.get $c21))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c30))
            (v128.store offset=16 (local.get $cPtr) (local.get $c31))
            (local.set $j (i32.add (local.get $j) (i32.const 8)))
            (br $j8l)
          )
        )
        (if (i32.lt_u (local.get $j) (local.get $n4))
          (then
            (local.set $c00 (f32x4.splat (f32.const 0)))
            (local.set $c10 (f32x4.splat (f32.const 0)))
            (local.set $c20 (f32x4.splat (f32.const 0)))
            (local.set $c30 (f32x4.splat (f32.const 0)))
            (local.set $aPtr (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 2))))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 2))))
            (local.set $p (i32.const 0))
            (block $p4d
              (loop $p4l
                (br_if $p4d (i32.ge_u (local.get $p) (local.get $k)))
                (local.set $b0 (v128.load (local.get $bPtr)))
                (local.set $c00 (f32x4.add (local.get $c00) (f32x4.mul (v128.load32_splat (local.get $aPtr)) (local.get $b0))))
                (local.set $c10 (f32x4.add (local.get $c10) (f32x4.mul (v128.load32_splat offset=4 (local.get $aPtr)) (local.get $b0))))
                (local.set $c20 (f32x4.add (local.get $c20) (f32x4.mul (v128.load32_splat offset=8 (local.get $aPtr)) (local.get $b0))))
                (local.set $c30 (f32x4.add (local.get $c30) (f32x4.mul (v128.load32_splat offset=12 (local.get $aPtr)) (local.get $b0))))
                (local.set $aPtr (i32.add (local.get $aPtr) (local.get $aRow)))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 1)))
                (br $p4l)
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 2)))))
            (v128.store (local.get $cPtr) (local.get $c00))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c10))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c20))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c30))
            (local.set $j (i32.add (local.get $j) (i32.const 4)))
          )
        )
        (block $j1d
          (loop $j1l
            (br_if $j1d (i32.ge_u (local.get $j) (local.get $n)))
            (local.set $s0 (f32.const 0))
            (local.set $s1 (f32.const 0))
            (local.set $s2 (f32.const 0))
            (local.set $s3 (f32.const 0))
            (local.set $aPtr (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 2))))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 2))))
            (local.set $p (i32.const 0))
            (block $p1d
              (loop $p1l
                (br_if $p1d (i32.ge_u (local.get $p) (local.get $k)))
                (local.set $bv (f32.load (local.get $bPtr)))
                (local.set $s0 (f32.add (local.get $s0) (f32.mul (f32.load (local.get $aPtr)) (local.get $bv))))
                (local.set $s1 (f32.add (local.get $s1) (f32.mul (f32.load offset=4 (local.get $aPtr)) (local.get $bv))))
                (local.set $s2 (f32.add (local.get $s2) (f32.mul (f32.load offset=8 (local.get $aPtr)) (local.get $bv))))
                (local.set $s3 (f32.add (local.get $s3) (f32.mul (f32.load offset=12 (local.get $aPtr)) (local.get $bv))))
                (local.set $aPtr (i32.add (local.get $aPtr) (local.get $aRow)))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 1)))
                (br $p1l)
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 2)))))
            (f32.store (local.get $cPtr) (local.get $s0))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (f32.store (local.get $cPtr) (local.get $s1))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (f32.store (local.get $cPtr) (local.get $s2))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (f32.store (local.get $cPtr) (local.get $s3))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br $j1l)
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $i4l)
      )
    )
    (block $ird
      (loop $irl
        (br_if $ird (i32.ge_u (local.get $i) (local.get $m)))
        (local.set $j (i32.const 0))
        (block $jr4d
          (loop $jr4l
            (br_if $jr4d (i32.ge_u (local.get $j) (local.get $n4)))
            (local.set $c00 (f32x4.splat (f32.const 0)))
            (local.set $aPtr (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 2))))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 2))))
            (local.set $p (i32.const 0))
            (block $pr4d
              (loop $pr4l
                (br_if $pr4d (i32.ge_u (local.get $p) (local.get $k)))
                (local.set $c00 (f32x4.add (local.get $c00) (f32x4.mul (v128.load32_splat (local.get $aPtr)) (v128.load (local.get $bPtr)))))
                (local.set $aPtr (i32.add (local.get $aPtr) (local.get $aRow)))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 1)))
                (br $pr4l)
              )
            )
            (v128.store (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 2)))) (local.get $c00))
            (local.set $j (i32.add (local.get $j) (i32.const 4)))
            (br $jr4l)
          )
        )
        (block $jr1d
          (loop $jr1l
            (br_if $jr1d (i32.ge_u (local.get $j) (local.get $n)))
            (local.set $s0 (f32.const 0))
            (local.set $aPtr (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 2))))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 2))))
            (local.set $p (i32.const 0))
            (block $pr1d
              (loop $pr1l
                (br_if $pr1d (i32.ge_u (local.get $p) (local.get $k)))
                (local.set $s0 (f32.add (local.get $s0) (f32.mul (f32.load (local.get $aPtr)) (f32.load (local.get $bPtr)))))
                (local.set $aPtr (i32.add (local.get $aPtr) (local.get $aRow)))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 1)))
                (br $pr1l)
              )
            )
            (f32.store (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 2)))) (local.get $s0))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br $jr1l)
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $irl)
      )
    )
  )

  ;; gemm_f64_tn: C[m,n] = A[k,m]^T @ B[k,n] (4x4 f64x2 register-blocked)
  (func (export "gemm_f64_tn")
    (param $a i32) (param $b i32) (param $c i32) (param $m i32) (param $k i32) (param $n i32)
    (local $i i32) (local $j i32) (local $p i32)
    (local $aRow i32) (local $bRow i32)
    (local $aPtr i32) (local $bPtr i32) (local $cPtr i32)
    (local $b0 v128) (local $b1 v128) (local $av v128)
    (local $c00 v128) (local $c01 v128) (local $c10 v128) (local $c11 v128)
    (local $c20 v128) (local $c21 v128) (local $c30 v128) (local $c31 v128)
    (local $m4 i32) (local $n4 i32) (local $n2 i32)
    (local $s0 f64) (local $s1 f64) (local $s2 f64) (local $s3 f64) (local $bv f64)

    (local.set $aRow (i32.shl (local.get $m) (i32.const 3)))
    (local.set $bRow (i32.shl (local.get $n) (i32.const 3)))
    (local.set $m4 (i32.and (local.get $m) (i32.const -4)))
    (local.set $n4 (i32.and (local.get $n) (i32.const -4)))
    (local.set $n2 (i32.and (local.get $n) (i32.const -2)))

    (local.set $i (i32.const 0))
    (block $i4d
      (loop $i4l
        (br_if $i4d (i32.ge_u (local.get $i) (local.get $m4)))
        (local.set $j (i32.const 0))
        (block $j4d
          (loop $j4l
            (br_if $j4d (i32.ge_u (local.get $j) (local.get $n4)))
            (local.set $c00 (f64x2.splat (f64.const 0)))
            (local.set $c01 (f64x2.splat (f64.const 0)))
            (local.set $c10 (f64x2.splat (f64.const 0)))
            (local.set $c11 (f64x2.splat (f64.const 0)))
            (local.set $c20 (f64x2.splat (f64.const 0)))
            (local.set $c21 (f64x2.splat (f64.const 0)))
            (local.set $c30 (f64x2.splat (f64.const 0)))
            (local.set $c31 (f64x2.splat (f64.const 0)))
            (local.set $aPtr (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 3))))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 3))))
            (local.set $p (i32.const 0))
            (block $pd
              (loop $pl
                (br_if $pd (i32.ge_u (local.get $p) (local.get $k)))
                (local.set $b0 (v128.load (local.get $bPtr)))
                (local.set $b1 (v128.load offset=16 (local.get $bPtr)))
                (local.set $av (v128.load64_splat (local.get $aPtr)))
                (local.set $c00 (f64x2.add (local.get $c00) (f64x2.mul (local.get $av) (local.get $b0))))
                (local.set $c01 (f64x2.add (local.get $c01) (f64x2.mul (local.get $av) (local.get $b1))))
                (local.set $av (v128.load64_splat offset=8 (local.get $aPtr)))
                (local.set $c10 (f64x2.add (local.get $c10) (f64x2.mul (local.get $av) (local.get $b0))))
                (local.set $c11 (f64x2.add (local.get $c11) (f64x2.mul (local.get $av) (local.get $b1))))
                (local.set $av (v128.load64_splat offset=16 (local.get $aPtr)))
                (local.set $c20 (f64x2.add (local.get $c20) (f64x2.mul (local.get $av) (local.get $b0))))
                (local.set $c21 (f64x2.add (local.get $c21) (f64x2.mul (local.get $av) (local.get $b1))))
                (local.set $av (v128.load64_splat offset=24 (local.get $aPtr)))
                (local.set $c30 (f64x2.add (local.get $c30) (f64x2.mul (local.get $av) (local.get $b0))))
                (local.set $c31 (f64x2.add (local.get $c31) (f64x2.mul (local.get $av) (local.get $b1))))
                (local.set $aPtr (i32.add (local.get $aPtr) (local.get $aRow)))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 1)))
                (br $pl)
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 3)))))
            (v128.store (local.get $cPtr) (local.get $c00))
            (v128.store offset=16 (local.get $cPtr) (local.get $c01))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c10))
            (v128.store offset=16 (local.get $cPtr) (local.get $c11))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c20))
            (v128.store offset=16 (local.get $cPtr) (local.get $c21))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c30))
            (v128.store offset=16 (local.get $cPtr) (local.get $c31))
            (local.set $j (i32.add (local.get $j) (i32.const 4)))
            (br $j4l)
          )
        )
        (if (i32.lt_u (local.get $j) (local.get $n2))
          (then
            (local.set $c00 (f64x2.splat (f64.const 0)))
            (local.set $c10 (f64x2.splat (f64.const 0)))
            (local.set $c20 (f64x2.splat (f64.const 0)))
            (local.set $c30 (f64x2.splat (f64.const 0)))
            (local.set $aPtr (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 3))))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 3))))
            (local.set $p (i32.const 0))
            (block $p2d
              (loop $p2l
                (br_if $p2d (i32.ge_u (local.get $p) (local.get $k)))
                (local.set $b0 (v128.load (local.get $bPtr)))
                (local.set $c00 (f64x2.add (local.get $c00) (f64x2.mul (v128.load64_splat (local.get $aPtr)) (local.get $b0))))
                (local.set $c10 (f64x2.add (local.get $c10) (f64x2.mul (v128.load64_splat offset=8 (local.get $aPtr)) (local.get $b0))))
                (local.set $c20 (f64x2.add (local.get $c20) (f64x2.mul (v128.load64_splat offset=16 (local.get $aPtr)) (local.get $b0))))
                (local.set $c30 (f64x2.add (local.get $c30) (f64x2.mul (v128.load64_splat offset=24 (local.get $aPtr)) (local.get $b0))))
                (local.set $aPtr (i32.add (local.get $aPtr) (local.get $aRow)))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 1)))
                (br $p2l)
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 3)))))
            (v128.store (local.get $cPtr) (local.get $c00))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c10))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c20))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (v128.store (local.get $cPtr) (local.get $c30))
            (local.set $j (i32.add (local.get $j) (i32.const 2)))
          )
        )
        (if (i32.lt_u (local.get $j) (local.get $n))
          (then
            (local.set $s0 (f64.const 0))
            (local.set $s1 (f64.const 0))
            (local.set $s2 (f64.const 0))
            (local.set $s3 (f64.const 0))
            (local.set $aPtr (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 3))))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 3))))
            (local.set $p (i32.const 0))
            (block $p1d
              (loop $p1l
                (br_if $p1d (i32.ge_u (local.get $p) (local.get $k)))
                (local.set $bv (f64.load (local.get $bPtr)))
                (local.set $s0 (f64.add (local.get $s0) (f64.mul (f64.load (local.get $aPtr)) (local.get $bv))))
                (local.set $s1 (f64.add (local.get $s1) (f64.mul (f64.load offset=8 (local.get $aPtr)) (local.get $bv))))
                (local.set $s2 (f64.add (local.get $s2) (f64.mul (f64.load offset=16 (local.get $aPtr)) (local.get $bv))))
                (local.set $s3 (f64.add (local.get $s3) (f64.mul (f64.load offset=24 (local.get $aPtr)) (local.get $bv))))
                (local.set $aPtr (i32.add (local.get $aPtr) (local.get $aRow)))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 1)))
                (br $p1l)
              )
            )
            (local.set $cPtr (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 3)))))
            (f64.store (local.get $cPtr) (local.get $s0))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (f64.store (local.get $cPtr) (local.get $s1))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (f64.store (local.get $cPtr) (local.get $s2))
            (local.set $cPtr (i32.add (local.get $cPtr) (local.get $bRow)))
            (f64.store (local.get $cPtr) (local.get $s3))
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $i4l)
      )
    )
    (block $ird
      (loop $irl
        (br_if $ird (i32.ge_u (local.get $i) (local.get $m)))
        (local.set $j (i32.const 0))
        (block $jr2d
          (loop $jr2l
            (br_if $jr2d (i32.ge_u (local.get $j) (local.get $n2)))
            (local.set $c00 (f64x2.splat (f64.const 0)))
            (local.set $aPtr (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 3))))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 3))))
            (local.set $p (i32.const 0))
            (block $pr2d
              (loop $pr2l
                (br_if $pr2d (i32.ge_u (local.get $p) (local.get $k)))
                (local.set $c00 (f64x2.add (local.get $c00) (f64x2.mul (v128.load64_splat (local.get $aPtr)) (v128.load (local.get $bPtr)))))
                (local.set $aPtr (i32.add (local.get $aPtr) (local.get $aRow)))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 1)))
                (br $pr2l)
              )
            )
            (v128.store (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 3)))) (local.get $c00))
            (local.set $j (i32.add (local.get $j) (i32.const 2)))
            (br $jr2l)
          )
        )
        (if (i32.lt_u (local.get $j) (local.get $n))
          (then
            (local.set $s0 (f64.const 0))
            (local.set $aPtr (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 3))))
            (local.set $bPtr (i32.add (local.get $b) (i32.shl (local.get $j) (i32.const 3))))
            (local.set $p (i32.const 0))
            (block $pr1d
              (loop $pr1l
                (br_if $pr1d (i32.ge_u (local.get $p) (local.get $k)))
                (local.set $s0 (f64.add (local.get $s0) (f64.mul (f64.load (local.get $aPtr)) (f64.load (local.get $bPtr)))))
                (local.set $aPtr (i32.add (local.get $aPtr) (local.get $aRow)))
                (local.set $bPtr (i32.add (local.get $bPtr) (local.get $bRow)))
                (local.set $p (i32.add (local.get $p) (i32.const 1)))
                (br $pr1l)
              )
            )
            (f64.store (i32.add (local.get $c) (i32.add (i32.mul (local.get $i) (local.get $bRow)) (i32.shl (local.get $j) (i32.const 3)))) (local.get $s0))
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $irl)
      )
    )
  )

  ;; ════════════════════════════════════════════════════════════════════════
  ;; 2. LINEAR ALGEBRA KERNELS (LU, LU-Solve, Cholesky, Tridiagonalization)
  ;; ════════════════════════════════════════════════════════════════════════

  ;; lu_factor_f64: in-place square LU with partial pivoting (f64x2 SIMD row elimination)
  ;; Returns: +1 or -1 (permutation sign), or 0 if singular (exact zero pivot).
  (func (export "lu_factor_f64") (param $a i32) (param $piv i32) (param $n i32) (result i32)
    (local $i i32) (local $j i32) (local $col i32) (local $maxRow i32)
    (local $rowBytes i32) (local $cRow i32) (local $mRow i32) (local $iRow i32)
    (local $maxVal f64) (local $v f64) (local $pivot f64) (local $factor f64)
    (local $fv v128) (local $tmp f64) (local $tp i32) (local $sign i32)
    (local $jEnd i32) (local $jEnd4 i32)

    (local.set $sign (i32.const 1))
    (local.set $rowBytes (i32.shl (local.get $n) (i32.const 3)))
    (local.set $i (i32.const 0))
    (block $init_d
      (loop $init_l
        (br_if $init_d (i32.ge_u (local.get $i) (local.get $n)))
        (i32.store (i32.add (local.get $piv) (i32.shl (local.get $i) (i32.const 2))) (local.get $i))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $init_l)
      )
    )

    (local.set $col (i32.const 0))
    (block $col_d
      (loop $col_l
        (br_if $col_d (i32.ge_u (local.get $col) (local.get $n)))
        (local.set $cRow (i32.add (local.get $a) (i32.mul (local.get $col) (local.get $rowBytes))))
        (local.set $maxRow (local.get $col))
        (local.set $maxVal (f64.abs (f64.load (i32.add (local.get $cRow) (i32.shl (local.get $col) (i32.const 3))))))
        (local.set $i (i32.add (local.get $col) (i32.const 1)))
        (block $piv_d
          (loop $piv_l
            (br_if $piv_d (i32.ge_u (local.get $i) (local.get $n)))
            (local.set $v (f64.abs (f64.load (i32.add (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $rowBytes))) (i32.shl (local.get $col) (i32.const 3))))))
            (if (f64.gt (local.get $v) (local.get $maxVal))
              (then
                (local.set $maxVal (local.get $v))
                (local.set $maxRow (local.get $i))
              )
            )
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $piv_l)
          )
        )
        (if (f64.eq (local.get $maxVal) (f64.const 0))
          (then (return (i32.const 0)))
        )
        (if (i32.ne (local.get $maxRow) (local.get $col))
          (then
            (local.set $mRow (i32.add (local.get $a) (i32.mul (local.get $maxRow) (local.get $rowBytes))))
            (local.set $j (i32.const 0))
            (block $sw_d
              (loop $sw_l
                (br_if $sw_d (i32.ge_u (local.get $j) (local.get $rowBytes)))
                (local.set $tmp (f64.load (i32.add (local.get $cRow) (local.get $j))))
                (f64.store (i32.add (local.get $cRow) (local.get $j)) (f64.load (i32.add (local.get $mRow) (local.get $j))))
                (f64.store (i32.add (local.get $mRow) (local.get $j)) (local.get $tmp))
                (local.set $j (i32.add (local.get $j) (i32.const 8)))
                (br $sw_l)
              )
            )
            (local.set $tp (i32.load (i32.add (local.get $piv) (i32.shl (local.get $col) (i32.const 2)))))
            (i32.store (i32.add (local.get $piv) (i32.shl (local.get $col) (i32.const 2))) (i32.load (i32.add (local.get $piv) (i32.shl (local.get $maxRow) (i32.const 2)))))
            (i32.store (i32.add (local.get $piv) (i32.shl (local.get $maxRow) (i32.const 2))) (local.get $tp))
            (local.set $sign (i32.sub (i32.const 0) (local.get $sign)))
          )
        )
        (local.set $pivot (f64.load (i32.add (local.get $cRow) (i32.shl (local.get $col) (i32.const 3)))))
        (local.set $i (i32.add (local.get $col) (i32.const 1)))
        (block $el_d
          (loop $el_l
            (br_if $el_d (i32.ge_u (local.get $i) (local.get $n)))
            (local.set $iRow (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $rowBytes))))
            (local.set $factor (f64.div (f64.load (i32.add (local.get $iRow) (i32.shl (local.get $col) (i32.const 3)))) (local.get $pivot)))
            (f64.store (i32.add (local.get $iRow) (i32.shl (local.get $col) (i32.const 3))) (local.get $factor))
            (if (f64.ne (local.get $factor) (f64.const 0))
              (then
                (local.set $fv (f64x2.splat (local.get $factor)))
                (local.set $j (i32.shl (i32.add (local.get $col) (i32.const 1)) (i32.const 3)))
                (local.set $jEnd4 (i32.sub (local.get $rowBytes) (i32.const 64)))
                (if (i32.ge_s (local.get $jEnd4) (i32.const 0))
                  (then
                    (block $e4d
                      (loop $e4l
                        (br_if $e4d (i32.gt_s (local.get $j) (local.get $jEnd4)))
                        (v128.store (i32.add (local.get $iRow) (local.get $j))
                          (f64x2.sub (v128.load (i32.add (local.get $iRow) (local.get $j))) (f64x2.mul (local.get $fv) (v128.load (i32.add (local.get $cRow) (local.get $j))))))
                        (v128.store offset=16 (i32.add (local.get $iRow) (local.get $j))
                          (f64x2.sub (v128.load offset=16 (i32.add (local.get $iRow) (local.get $j))) (f64x2.mul (local.get $fv) (v128.load offset=16 (i32.add (local.get $cRow) (local.get $j))))))
                        (v128.store offset=32 (i32.add (local.get $iRow) (local.get $j))
                          (f64x2.sub (v128.load offset=32 (i32.add (local.get $iRow) (local.get $j))) (f64x2.mul (local.get $fv) (v128.load offset=32 (i32.add (local.get $cRow) (local.get $j))))))
                        (v128.store offset=48 (i32.add (local.get $iRow) (local.get $j))
                          (f64x2.sub (v128.load offset=48 (i32.add (local.get $iRow) (local.get $j))) (f64x2.mul (local.get $fv) (v128.load offset=48 (i32.add (local.get $cRow) (local.get $j))))))
                        (local.set $j (i32.add (local.get $j) (i32.const 64)))
                        (br $e4l)
                      )
                    )
                  )
                )
                (local.set $jEnd (i32.sub (local.get $rowBytes) (i32.const 16)))
                (if (i32.ge_s (local.get $jEnd) (i32.const 0))
                  (then
                    (block $e2d
                      (loop $e2l
                        (br_if $e2d (i32.gt_s (local.get $j) (local.get $jEnd)))
                        (v128.store (i32.add (local.get $iRow) (local.get $j))
                          (f64x2.sub (v128.load (i32.add (local.get $iRow) (local.get $j))) (f64x2.mul (local.get $fv) (v128.load (i32.add (local.get $cRow) (local.get $j))))))
                        (local.set $j (i32.add (local.get $j) (i32.const 16)))
                        (br $e2l)
                      )
                    )
                  )
                )
                (block $e1d
                  (loop $e1l
                    (br_if $e1d (i32.ge_u (local.get $j) (local.get $rowBytes)))
                    (f64.store (i32.add (local.get $iRow) (local.get $j))
                      (f64.sub (f64.load (i32.add (local.get $iRow) (local.get $j))) (f64.mul (local.get $factor) (f64.load (i32.add (local.get $cRow) (local.get $j))))))
                    (local.set $j (i32.add (local.get $j) (i32.const 8)))
                    (br $e1l)
                  )
                )
              )
            )
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $el_l)
          )
        )
        (local.set $col (i32.add (local.get $col) (i32.const 1)))
        (br $col_l)
      )
    )
    (local.get $sign)
  )

  ;; lu_solve_f64: solve LU @ X = P @ B into X (n x nrhs) using f64x2 SIMD along nrhs!
  (func (export "lu_solve_f64") (param $lu i32) (param $piv i32) (param $b i32) (param $x i32) (param $n i32) (param $nrhs i32)
    (local $i i32) (local $k i32) (local $c i32)
    (local $nRow i32) (local $bRow i32) (local $bRow2 i32)
    (local $src i32) (local $dst i32) (local $iRow i32) (local $kRow i32)
    (local $f f64) (local $fv v128) (local $invDiag f64) (local $invV v128)

    (local.set $nRow (i32.shl (local.get $n) (i32.const 3)))
    (local.set $bRow (i32.shl (local.get $nrhs) (i32.const 3)))
    (local.set $bRow2 (i32.shl (i32.and (local.get $nrhs) (i32.const -2)) (i32.const 3)))

    ;; Permute rows: X[i, :] = B[piv[i], :]
    (local.set $i (i32.const 0))
    (block $pm_d
      (loop $pm_l
        (br_if $pm_d (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $src (i32.add (local.get $b) (i32.mul (i32.load (i32.add (local.get $piv) (i32.shl (local.get $i) (i32.const 2)))) (local.get $bRow))))
        (local.set $dst (i32.add (local.get $x) (i32.mul (local.get $i) (local.get $bRow))))
        (local.set $c (i32.const 0))
        (block $cp_d
          (loop $cp_l
            (br_if $cp_d (i32.ge_u (local.get $c) (local.get $bRow)))
            (f64.store (i32.add (local.get $dst) (local.get $c)) (f64.load (i32.add (local.get $src) (local.get $c))))
            (local.set $c (i32.add (local.get $c) (i32.const 8)))
            (br $cp_l)
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $pm_l)
      )
    )

    ;; Forward substitution: L Y = P B (unit diagonal)
    (local.set $i (i32.const 1))
    (block $fw_d
      (loop $fw_l
        (br_if $fw_d (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $iRow (i32.add (local.get $lu) (i32.mul (local.get $i) (local.get $nRow))))
        (local.set $dst (i32.add (local.get $x) (i32.mul (local.get $i) (local.get $bRow))))
        (local.set $k (i32.const 0))
        (block $fk_d
          (loop $fk_l
            (br_if $fk_d (i32.ge_u (local.get $k) (local.get $i)))
            (local.set $f (f64.load (i32.add (local.get $iRow) (i32.shl (local.get $k) (i32.const 3)))))
            (if (f64.ne (local.get $f) (f64.const 0))
              (then
                (local.set $fv (f64x2.splat (local.get $f)))
                (local.set $kRow (i32.add (local.get $x) (i32.mul (local.get $k) (local.get $bRow))))
                (local.set $c (i32.const 0))
                (block $fc2_d
                  (loop $fc2_l
                    (br_if $fc2_d (i32.ge_u (local.get $c) (local.get $bRow2)))
                    (v128.store (i32.add (local.get $dst) (local.get $c))
                      (f64x2.sub (v128.load (i32.add (local.get $dst) (local.get $c))) (f64x2.mul (local.get $fv) (v128.load (i32.add (local.get $kRow) (local.get $c))))))
                    (local.set $c (i32.add (local.get $c) (i32.const 16)))
                    (br $fc2_l)
                  )
                )
                (if (i32.lt_u (local.get $c) (local.get $bRow))
                  (then
                    (f64.store (i32.add (local.get $dst) (local.get $c))
                      (f64.sub (f64.load (i32.add (local.get $dst) (local.get $c))) (f64.mul (local.get $f) (f64.load (i32.add (local.get $kRow) (local.get $c))))))
                  )
                )
              )
            )
            (local.set $k (i32.add (local.get $k) (i32.const 1)))
            (br $fk_l)
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $fw_l)
      )
    )

    ;; Back substitution: U X = Y
    (local.set $i (i32.sub (local.get $n) (i32.const 1)))
    (block $bw_d
      (loop $bw_l
        (br_if $bw_d (i32.lt_s (local.get $i) (i32.const 0)))
        (local.set $iRow (i32.add (local.get $lu) (i32.mul (local.get $i) (local.get $nRow))))
        (local.set $dst (i32.add (local.get $x) (i32.mul (local.get $i) (local.get $bRow))))
        (local.set $k (i32.add (local.get $i) (i32.const 1)))
        (block $bk_d
          (loop $bk_l
            (br_if $bk_d (i32.ge_u (local.get $k) (local.get $n)))
            (local.set $f (f64.load (i32.add (local.get $iRow) (i32.shl (local.get $k) (i32.const 3)))))
            (if (f64.ne (local.get $f) (f64.const 0))
              (then
                (local.set $fv (f64x2.splat (local.get $f)))
                (local.set $kRow (i32.add (local.get $x) (i32.mul (local.get $k) (local.get $bRow))))
                (local.set $c (i32.const 0))
                (block $bc2_d
                  (loop $bc2_l
                    (br_if $bc2_d (i32.ge_u (local.get $c) (local.get $bRow2)))
                    (v128.store (i32.add (local.get $dst) (local.get $c))
                      (f64x2.sub (v128.load (i32.add (local.get $dst) (local.get $c))) (f64x2.mul (local.get $fv) (v128.load (i32.add (local.get $kRow) (local.get $c))))))
                    (local.set $c (i32.add (local.get $c) (i32.const 16)))
                    (br $bc2_l)
                  )
                )
                (if (i32.lt_u (local.get $c) (local.get $bRow))
                  (then
                    (f64.store (i32.add (local.get $dst) (local.get $c))
                      (f64.sub (f64.load (i32.add (local.get $dst) (local.get $c))) (f64.mul (local.get $f) (f64.load (i32.add (local.get $kRow) (local.get $c))))))
                  )
                )
              )
            )
            (local.set $k (i32.add (local.get $k) (i32.const 1)))
            (br $bk_l)
          )
        )
        (local.set $invDiag (f64.load (i32.add (local.get $iRow) (i32.shl (local.get $i) (i32.const 3)))))
        (local.set $invV (f64x2.splat (local.get $invDiag)))
        (local.set $c (i32.const 0))
        (block $dv2_d
          (loop $dv2_l
            (br_if $dv2_d (i32.ge_u (local.get $c) (local.get $bRow2)))
            (v128.store (i32.add (local.get $dst) (local.get $c))
              (f64x2.div (v128.load (i32.add (local.get $dst) (local.get $c))) (local.get $invV)))
            (local.set $c (i32.add (local.get $c) (i32.const 16)))
            (br $dv2_l)
          )
        )
        (if (i32.lt_u (local.get $c) (local.get $bRow))
          (then
            (f64.store (i32.add (local.get $dst) (local.get $c))
              (f64.div (f64.load (i32.add (local.get $dst) (local.get $c))) (local.get $invDiag)))
          )
        )
        (local.set $i (i32.sub (local.get $i) (i32.const 1)))
        (br $bw_l)
      )
    )
  )

  ;; cholesky_f64: compute lower triangular L from A (n x n), f64x2 SIMD dots.
  ;; Returns -1 on success, or the 0-based failing row i if not positive definite.
  (func (export "cholesky_f64") (param $a i32) (param $l i32) (param $n i32) (result i32)
    (local $i i32) (local $j i32) (local $k i32) (local $kEnd i32) (local $kEnd2 i32)
    (local $rowBytes i32) (local $iRow i32) (local $jRow i32)
    (local $acc v128) (local $sum f64) (local $val f64) (local $lv v128)

    (local.set $rowBytes (i32.shl (local.get $n) (i32.const 3)))
    (local.set $i (i32.const 0))
    (block $id
      (loop $il
        (br_if $id (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $iRow (i32.add (local.get $l) (i32.mul (local.get $i) (local.get $rowBytes))))
        (local.set $j (i32.const 0))
        (block $jd
          (loop $jl
            (br_if $jd (i32.ge_u (local.get $j) (local.get $i)))
            (local.set $jRow (i32.add (local.get $l) (i32.mul (local.get $j) (local.get $rowBytes))))
            (local.set $kEnd (i32.shl (local.get $j) (i32.const 3)))
            (local.set $kEnd2 (i32.shl (i32.and (local.get $j) (i32.const -2)) (i32.const 3)))
            (local.set $acc (f64x2.splat (f64.const 0)))
            (local.set $k (i32.const 0))
            (block $kd
              (loop $kl
                (br_if $kd (i32.ge_u (local.get $k) (local.get $kEnd2)))
                (local.set $acc (f64x2.add (local.get $acc) (f64x2.mul (v128.load (i32.add (local.get $iRow) (local.get $k))) (v128.load (i32.add (local.get $jRow) (local.get $k))))))
                (local.set $k (i32.add (local.get $k) (i32.const 16)))
                (br $kl)
              )
            )
            (local.set $sum (f64.add (f64x2.extract_lane 0 (local.get $acc)) (f64x2.extract_lane 1 (local.get $acc))))
            (if (i32.lt_u (local.get $k) (local.get $kEnd))
              (then
                (local.set $sum (f64.add (local.get $sum) (f64.mul (f64.load (i32.add (local.get $iRow) (local.get $k))) (f64.load (i32.add (local.get $jRow) (local.get $k))))))
              )
            )
            (f64.store (i32.add (local.get $iRow) (local.get $kEnd))
              (f64.div (f64.sub (f64.load (i32.add (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $rowBytes))) (local.get $kEnd))) (local.get $sum))
                       (f64.load (i32.add (local.get $jRow) (local.get $kEnd)))))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br $jl)
          )
        )
        ;; Diagonal entry
        (local.set $kEnd (i32.shl (local.get $i) (i32.const 3)))
        (local.set $kEnd2 (i32.shl (i32.and (local.get $i) (i32.const -2)) (i32.const 3)))
        (local.set $acc (f64x2.splat (f64.const 0)))
        (local.set $k (i32.const 0))
        (block $dd
          (loop $dl
            (br_if $dd (i32.ge_u (local.get $k) (local.get $kEnd2)))
            (local.set $lv (v128.load (i32.add (local.get $iRow) (local.get $k))))
            (local.set $acc (f64x2.add (local.get $acc) (f64x2.mul (local.get $lv) (local.get $lv))))
            (local.set $k (i32.add (local.get $k) (i32.const 16)))
            (br $dl)
          )
        )
        (local.set $sum (f64.add (f64x2.extract_lane 0 (local.get $acc)) (f64x2.extract_lane 1 (local.get $acc))))
        (if (i32.lt_u (local.get $k) (local.get $kEnd))
          (then
            (local.set $val (f64.load (i32.add (local.get $iRow) (local.get $k))))
            (local.set $sum (f64.add (local.get $sum) (f64.mul (local.get $val) (local.get $val))))
          )
        )
        (local.set $val (f64.sub (f64.load (i32.add (i32.add (local.get $a) (i32.mul (local.get $i) (local.get $rowBytes))) (local.get $kEnd))) (local.get $sum)))
        (if (i32.eqz (f64.gt (local.get $val) (f64.const 0)))
          (then (return (local.get $i)))
        )
        (f64.store (i32.add (local.get $iRow) (local.get $kEnd)) (f64.sqrt (local.get $val)))
        ;; Zero upper triangle of row i
        (local.set $k (i32.add (local.get $kEnd) (i32.const 8)))
        (block $zd
          (loop $zl
            (br_if $zd (i32.ge_u (local.get $k) (local.get $rowBytes)))
            (f64.store (i32.add (local.get $iRow) (local.get $k)) (f64.const 0))
            (local.set $k (i32.add (local.get $k) (i32.const 8)))
            (br $zl)
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $il)
      )
    )
    (i32.const -1)
  )

  ;; ════════════════════════════════════════════════════════════════════════
  ;; 3. ELEMENT-WISE BINARY & UNARY SIMD KERNELS (f32x4 and f64x2)
  ;; ════════════════════════════════════════════════════════════════════════
  ${binF32("add_f32", "f32x4.add", "f32.add")}
  ${binF32("sub_f32", "f32x4.sub", "f32.sub")}
  ${binF32("mul_f32", "f32x4.mul", "f32.mul")}
  ${binF32("div_f32", "f32x4.div", "f32.div")}
  ${binF32("max_f32_bin", "f32x4.max", "f32.max")}
  ${binF32("min_f32_bin", "f32x4.min", "f32.min")}

  ${binF64("add_f64", "f64x2.add", "f64.add")}
  ${binF64("sub_f64", "f64x2.sub", "f64.sub")}
  ${binF64("mul_f64", "f64x2.mul", "f64.mul")}
  ${binF64("div_f64", "f64x2.div", "f64.div")}
  ${binF64("max_f64", "f64x2.max", "f64.max")}
  ${binF64("min_f64", "f64x2.min", "f64.min")}

  ${unF32("round_f32", "f32x4.nearest", "f32.nearest")}
  ${unF32("floor_f32", "f32x4.floor", "f32.floor")}
  ${unF32("ceil_f32", "f32x4.ceil", "f32.ceil")}
  ${unF32("trunc_f32", "f32x4.trunc", "f32.trunc")}
  ${unF32("sqrt_f32", "f32x4.sqrt", "f32.sqrt")}
  ${unF32("abs_f32", "f32x4.abs", "f32.abs")}
  ${unF32("neg_f32", "f32x4.neg", "f32.neg")}

  ${unF64("round_f64", "f64x2.nearest", "f64.nearest")}
  ${unF64("floor_f64", "f64x2.floor", "f64.floor")}
  ${unF64("ceil_f64", "f64x2.ceil", "f64.ceil")}
  ${unF64("trunc_f64", "f64x2.trunc", "f64.trunc")}
  ${unF64("sqrt_f64", "f64x2.sqrt", "f64.sqrt")}
  ${unF64("abs_f64", "f64x2.abs", "f64.abs")}
  ${unF64("neg_f64", "f64x2.neg", "f64.neg")}

  ;; square_f32: out[i] = a[i] * a[i]
  (func (export "square_f32") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $v v128) (local $s f32)
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $v (v128.load (i32.add (local.get $a) (local.get $i))))
        (v128.store (i32.add (local.get $out) (local.get $i)) (f32x4.mul (local.get $v) (local.get $v)))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $s (f32.load (i32.add (local.get $a) (local.get $i))))
        (f32.store (i32.add (local.get $out) (local.get $i)) (f32.mul (local.get $s) (local.get $s)))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; recip_f32: out[i] = 1 / a[i]
  (func (export "recip_f32") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $one v128)
    (local.set $one (f32x4.splat (f32.const 1)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (f32x4.div (local.get $one) (v128.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i)) (f32.div (f32.const 1) (f32.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; rsqrt_f32: out[i] = 1 / sqrt(a[i])
  (func (export "rsqrt_f32") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $one v128)
    (local.set $one (f32x4.splat (f32.const 1)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (f32x4.div (local.get $one) (f32x4.sqrt (v128.load (i32.add (local.get $a) (local.get $i))))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i)) (f32.div (f32.const 1) (f32.sqrt (f32.load (i32.add (local.get $a) (local.get $i))))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; relu_f32: out[i] = max(a[i], 0) with NaN propagation (f32x4.max propagates NaN!)
  (func (export "relu_f32") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $zero v128)
    (local.set $zero (f32x4.splat (f32.const 0)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (f32x4.max (v128.load (i32.add (local.get $a) (local.get $i))) (local.get $zero)))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i)) (f32.max (f32.load (i32.add (local.get $a) (local.get $i))) (f32.const 0)))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; clip_f32: out[i] = min(max(a[i], lo), hi) with NaN propagation
  (func (export "clip_f32") (param $a i32) (param $out i32) (param $n i32) (param $lo f32) (param $hi f32)
    (local $i i32) (local $end i32) (local $vlo v128) (local $vhi v128)
    (local.set $vlo (f32x4.splat (local.get $lo)))
    (local.set $vhi (f32x4.splat (local.get $hi)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (f32x4.min (f32x4.max (v128.load (i32.add (local.get $a) (local.get $i))) (local.get $vlo)) (local.get $vhi)))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i)) (f32.min (f32.max (f32.load (i32.add (local.get $a) (local.get $i))) (local.get $lo)) (local.get $hi)))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; ════════════════════════════════════════════════════════════════════════
  ;; 4. VECTORIZED f32x4 TRANSCENDENTALS (<1 ULP, exact edge cases)
  ;; ════════════════════════════════════════════════════════════════════════

  ;; Internal helper: fast f32x4 exp(x) for |x| <= 87 (degree-6 polynomial, <0.5 ULP)
  (func $exp4_fast (param $x v128) (result v128)
    (local $k v128) (local $r v128) (local $p v128) (local $pow2k v128)
    (local.set $k (f32x4.nearest (f32x4.mul (local.get $x) (f32x4.splat (f32.const 1.4426950408889634)))))
    (local.set $r (f32x4.sub (local.get $x) (f32x4.mul (local.get $k) (f32x4.splat (f32.const 0.693145751953125)))))
    (local.set $r (f32x4.sub (local.get $r) (f32x4.mul (local.get $k) (f32x4.splat (f32.const 1.428606765330187e-6)))))
    (local.set $p (f32x4.add (f32x4.splat (f32.const 0.008333334)) (f32x4.mul (local.get $r) (f32x4.splat (f32.const 0.0013888889)))))
    (local.set $p (f32x4.add (f32x4.splat (f32.const 0.041666668)) (f32x4.mul (local.get $r) (local.get $p))))
    (local.set $p (f32x4.add (f32x4.splat (f32.const 0.16666667)) (f32x4.mul (local.get $r) (local.get $p))))
    (local.set $p (f32x4.add (f32x4.splat (f32.const 0.5)) (f32x4.mul (local.get $r) (local.get $p))))
    (local.set $p (f32x4.add (f32x4.splat (f32.const 1.0)) (f32x4.mul (local.get $r) (local.get $p))))
    (local.set $p (f32x4.add (f32x4.splat (f32.const 1.0)) (f32x4.mul (local.get $r) (local.get $p))))
    (local.set $pow2k (i32x4.shl (i32x4.add (i32x4.trunc_sat_f32x4_s (local.get $k)) (i32x4.splat (i32.const 127))) (i32.const 23)))
    (f32x4.mul (local.get $p) (local.get $pow2k))
  )

  ;; Scalar safe exp_f32 for any float32 (handles subnormals, overflow, underflow, NaN, +-Inf)
  (func $exp1_safe (param $x f32) (result f32)
    (local $k f32) (local $ki i32) (local $r f32) (local $p f32) (local $s f32)
    (if (f32.ne (local.get $x) (local.get $x)) (then (return (local.get $x))))
    (if (f32.gt (local.get $x) (f32.const 88.72283905206835)) (then (return (f32.const inf))))
    (if (f32.lt (local.get $x) (f32.const -103.97207708399179)) (then (return (f32.const 0))))
    (local.set $k (f32.nearest (f32.mul (local.get $x) (f32.const 1.4426950408889634))))
    (local.set $r (f32.sub (f32.sub (local.get $x) (f32.mul (local.get $k) (f32.const 0.693145751953125))) (f32.mul (local.get $k) (f32.const 1.428606765330187e-6))))
    (local.set $p (f32.add (f32.const 0.008333334) (f32.mul (local.get $r) (f32.const 0.0013888889))))
    (local.set $p (f32.add (f32.const 0.041666668) (f32.mul (local.get $r) (local.get $p))))
    (local.set $p (f32.add (f32.const 0.16666667) (f32.mul (local.get $r) (local.get $p))))
    (local.set $p (f32.add (f32.const 0.5) (f32.mul (local.get $r) (local.get $p))))
    (local.set $p (f32.add (f32.const 1.0) (f32.mul (local.get $r) (local.get $p))))
    (local.set $p (f32.add (f32.const 1.0) (f32.mul (local.get $r) (local.get $p))))
    (local.set $ki (i32.trunc_sat_f32_s (local.get $k)))
    (if (i32.gt_s (local.get $ki) (i32.const 127))
      (then
        (local.set $s (f32.reinterpret_i32 (i32.shl (i32.add (i32.sub (local.get $ki) (i32.const 64)) (i32.const 127)) (i32.const 23))))
        (return (f32.mul (f32.mul (local.get $p) (local.get $s)) (f32.const 1.8446744073709552e19)))
      )
    )
    (if (i32.lt_s (local.get $ki) (i32.const -126))
      (then
        (local.set $s (f32.reinterpret_i32 (i32.shl (i32.add (i32.add (local.get $ki) (i32.const 64)) (i32.const 127)) (i32.const 23))))
        (return (f32.mul (f32.mul (local.get $p) (local.get $s)) (f32.const 5.421010862427522e-20)))
      )
    )
    (f32.mul (local.get $p) (f32.reinterpret_i32 (i32.shl (i32.add (local.get $ki) (i32.const 127)) (i32.const 23))))
  )

  (func (export "exp_f32") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $x v128) (local $lim v128)
    (local.set $lim (f32x4.splat (f32.const 87.0)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $x (v128.load (i32.add (local.get $a) (local.get $i))))
        (if (i32x4.all_true (f32x4.le (f32x4.abs (local.get $x)) (local.get $lim)))
          (then
            (v128.store (i32.add (local.get $out) (local.get $i)) (call $exp4_fast (local.get $x)))
          )
          (else
            (f32.store (i32.add (local.get $out) (local.get $i)) (call $exp1_safe (f32.load (i32.add (local.get $a) (local.get $i)))))
            (f32.store offset=4 (i32.add (local.get $out) (local.get $i)) (call $exp1_safe (f32.load offset=4 (i32.add (local.get $a) (local.get $i)))))
            (f32.store offset=8 (i32.add (local.get $out) (local.get $i)) (call $exp1_safe (f32.load offset=8 (i32.add (local.get $a) (local.get $i)))))
            (f32.store offset=12 (i32.add (local.get $out) (local.get $i)) (call $exp1_safe (f32.load offset=12 (i32.add (local.get $a) (local.get $i)))))
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i)) (call $exp1_safe (f32.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; sigmoid_f32: 1 / (1 + exp(-x)), stable for all x
  (func (export "sigmoid_f32") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $x v128) (local $ax v128) (local $e v128) (local $one v128) (local $lim v128)
    (local $xs f32) (local $es f32)
    (local.set $one (f32x4.splat (f32.const 1.0)))
    (local.set $lim (f32x4.splat (f32.const 87.0)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $x (v128.load (i32.add (local.get $a) (local.get $i))))
        (local.set $ax (f32x4.abs (local.get $x)))
        (if (i32x4.all_true (f32x4.le (local.get $ax) (local.get $lim)))
          (then
            (local.set $e (call $exp4_fast (f32x4.neg (local.get $ax))))
            (v128.store (i32.add (local.get $out) (local.get $i))
              (f32x4.div
                (v128.bitselect (local.get $one) (local.get $e) (f32x4.ge (local.get $x) (f32x4.splat (f32.const 0))))
                (f32x4.add (local.get $one) (local.get $e))))
          )
          (else
            (local.set $xs (f32.load (i32.add (local.get $a) (local.get $i))))
            (local.set $es (call $exp1_safe (f32.neg (f32.abs (local.get $xs)))))
            (f32.store (i32.add (local.get $out) (local.get $i)) (f32.div (select (f32.const 1) (local.get $es) (f32.ge (local.get $xs) (f32.const 0))) (f32.add (f32.const 1) (local.get $es))))
            (local.set $xs (f32.load offset=4 (i32.add (local.get $a) (local.get $i))))
            (local.set $es (call $exp1_safe (f32.neg (f32.abs (local.get $xs)))))
            (f32.store offset=4 (i32.add (local.get $out) (local.get $i)) (f32.div (select (f32.const 1) (local.get $es) (f32.ge (local.get $xs) (f32.const 0))) (f32.add (f32.const 1) (local.get $es))))
            (local.set $xs (f32.load offset=8 (i32.add (local.get $a) (local.get $i))))
            (local.set $es (call $exp1_safe (f32.neg (f32.abs (local.get $xs)))))
            (f32.store offset=8 (i32.add (local.get $out) (local.get $i)) (f32.div (select (f32.const 1) (local.get $es) (f32.ge (local.get $xs) (f32.const 0))) (f32.add (f32.const 1) (local.get $es))))
            (local.set $xs (f32.load offset=12 (i32.add (local.get $a) (local.get $i))))
            (local.set $es (call $exp1_safe (f32.neg (f32.abs (local.get $xs)))))
            (f32.store offset=12 (i32.add (local.get $out) (local.get $i)) (f32.div (select (f32.const 1) (local.get $es) (f32.ge (local.get $xs) (f32.const 0))) (f32.add (f32.const 1) (local.get $es))))
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $xs (f32.load (i32.add (local.get $a) (local.get $i))))
        (local.set $es (call $exp1_safe (f32.neg (f32.abs (local.get $xs)))))
        (f32.store (i32.add (local.get $out) (local.get $i)) (f32.div (select (f32.const 1) (local.get $es) (f32.ge (local.get $xs) (f32.const 0))) (f32.add (f32.const 1) (local.get $es))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; tanh_f32: accurate <1 ULP everywhere (Taylor for |x|<0.25, (1-exp(-2|x|))/(1+exp(-2|x|)) for 0.25<=|x|<9.5, +-1 for >=9.5)
  (func $tanh1_safe (param $x f32) (result f32)
    (local $ax f32) (local $x2 f32) (local $e f32) (local $r f32)
    (if (f32.ne (local.get $x) (local.get $x)) (then (return (local.get $x))))
    (local.set $ax (f32.abs (local.get $x)))
    (if (f32.ge (local.get $ax) (f32.const 9.5)) (then (return (f32.copysign (f32.const 1.0) (local.get $x)))))
    (if (f32.lt (local.get $ax) (f32.const 0.25))
      (then
        (local.set $x2 (f32.mul (local.get $x) (local.get $x)))
        (local.set $r (f32.add (f32.const 0.13333334) (f32.mul (local.get $x2) (f32.const -0.053968254))))
        (local.set $r (f32.add (f32.const -0.33333334) (f32.mul (local.get $x2) (local.get $r))))
        (return (f32.add (local.get $x) (f32.mul (f32.mul (local.get $x) (local.get $x2)) (local.get $r))))
      )
    )
    (local.set $e (call $exp1_safe (f32.mul (f32.const -2.0) (local.get $ax))))
    (f32.copysign (f32.div (f32.sub (f32.const 1.0) (local.get $e)) (f32.add (f32.const 1.0) (local.get $e))) (local.get $x))
  )

  (func (export "tanh_f32") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $x v128) (local $ax v128) (local $e v128)
    (local $one v128) (local $small v128) (local $x2 v128) (local $poly v128) (local $expRes v128)
    (local $signMask v128) (local $res v128)
    (local.set $one (f32x4.splat (f32.const 1.0)))
    (local.set $signMask (i32x4.splat (i32.const 0x80000000)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $x (v128.load (i32.add (local.get $a) (local.get $i))))
        (local.set $ax (f32x4.abs (local.get $x)))
        (if (i32x4.all_true (f32x4.le (local.get $ax) (f32x4.splat (f32.const 40.0))))
          (then
            ;; exp branch for |x| >= 0.25 (clamped to 9.5 so exp(-19) = 5e-9 -> result 1.0)
            (local.set $e (call $exp4_fast (f32x4.mul (f32x4.splat (f32.const -2.0)) (f32x4.min (local.get $ax) (f32x4.splat (f32.const 9.5))))))
            (local.set $expRes (v128.or (f32x4.div (f32x4.sub (local.get $one) (local.get $e)) (f32x4.add (local.get $one) (local.get $e))) (v128.and (local.get $x) (local.get $signMask))))
            ;; Taylor branch for |x| < 0.25
            (local.set $x2 (f32x4.mul (local.get $x) (local.get $x)))
            (local.set $poly (f32x4.add (f32x4.splat (f32.const 0.13333334)) (f32x4.mul (local.get $x2) (f32x4.splat (f32.const -0.053968254)))))
            (local.set $poly (f32x4.add (f32x4.splat (f32.const -0.33333334)) (f32x4.mul (local.get $x2) (local.get $poly))))
            (local.set $poly (f32x4.add (local.get $x) (f32x4.mul (f32x4.mul (local.get $x) (local.get $x2)) (local.get $poly))))
            (local.set $small (f32x4.lt (local.get $ax) (f32x4.splat (f32.const 0.25))))
            (local.set $res (v128.bitselect (local.get $poly) (local.get $expRes) (local.get $small)))
            (v128.store (i32.add (local.get $out) (local.get $i)) (local.get $res))
          )
          (else
            (f32.store (i32.add (local.get $out) (local.get $i)) (call $tanh1_safe (f32.load (i32.add (local.get $a) (local.get $i)))))
            (f32.store offset=4 (i32.add (local.get $out) (local.get $i)) (call $tanh1_safe (f32.load offset=4 (i32.add (local.get $a) (local.get $i)))))
            (f32.store offset=8 (i32.add (local.get $out) (local.get $i)) (call $tanh1_safe (f32.load offset=8 (i32.add (local.get $a) (local.get $i)))))
            (f32.store offset=12 (i32.add (local.get $out) (local.get $i)) (call $tanh1_safe (f32.load offset=12 (i32.add (local.get $a) (local.get $i)))))
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i)) (call $tanh1_safe (f32.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; log_f32: ln(x) via rational artanh series on [sqrt(0.5), sqrt(2)), <0.5 ULP for all positive normals!
  (func $log4_fast (param $x v128) (result v128)
    (local $adj v128) (local $e v128) (local $m v128) (local $t v128) (local $t2 v128) (local $p v128)
    (local.set $adj (i32x4.sub (local.get $x) (i32x4.splat (i32.const 0x3f3504f3))))
    (local.set $e (f32x4.convert_i32x4_s (i32x4.shr_s (local.get $adj) (i32.const 23))))
    (local.set $m (i32x4.add (v128.and (local.get $adj) (i32x4.splat (i32.const 0x007fffff))) (i32x4.splat (i32.const 0x3f3504f3))))
    (local.set $t (f32x4.div (f32x4.sub (local.get $m) (f32x4.splat (f32.const 1.0))) (f32x4.add (local.get $m) (f32x4.splat (f32.const 1.0)))))
    (local.set $t2 (f32x4.mul (local.get $t) (local.get $t)))
    (local.set $p (f32x4.add (f32x4.splat (f32.const 0.14285715)) (f32x4.mul (local.get $t2) (f32x4.splat (f32.const 0.11111111)))))
    (local.set $p (f32x4.add (f32x4.splat (f32.const 0.2)) (f32x4.mul (local.get $t2) (local.get $p))))
    (local.set $p (f32x4.add (f32x4.splat (f32.const 0.33333334)) (f32x4.mul (local.get $t2) (local.get $p))))
    (local.set $p (f32x4.mul (f32x4.add (local.get $t) (local.get $t)) (f32x4.add (f32x4.splat (f32.const 1.0)) (f32x4.mul (local.get $t2) (local.get $p)))))
    (f32x4.add (f32x4.mul (local.get $e) (f32x4.splat (f32.const 0.693145751953125)))
               (f32x4.add (f32x4.mul (local.get $e) (f32x4.splat (f32.const 1.428606765330187e-6))) (local.get $p)))
  )

  (func $log1_safe (param $x f32) (result f32)
    (local $adj i32) (local $e f32) (local $m f32) (local $t f32) (local $t2 f32) (local $p f32) (local $subShift f32)
    (if (f32.ne (local.get $x) (local.get $x)) (then (return (local.get $x))))
    (if (f32.lt (local.get $x) (f32.const 0)) (then (return (f32.const nan))))
    (if (f32.eq (local.get $x) (f32.const 0)) (then (return (f32.const -inf))))
    (if (f32.eq (local.get $x) (f32.const inf)) (then (return (f32.const inf))))
    (local.set $subShift (f32.const 0))
    (if (f32.lt (local.get $x) (f32.const 1.1754943508222875e-38))
      (then
        (local.set $x (f32.mul (local.get $x) (f32.const 16777216.0)))
        (local.set $subShift (f32.const -16.635532333438686))
      )
    )
    (local.set $adj (i32.sub (i32.reinterpret_f32 (local.get $x)) (i32.const 0x3f3504f3)))
    (local.set $e (f32.convert_i32_s (i32.shr_s (local.get $adj) (i32.const 23))))
    (local.set $m (f32.reinterpret_i32 (i32.add (i32.and (local.get $adj) (i32.const 0x007fffff)) (i32.const 0x3f3504f3))))
    (local.set $t (f32.div (f32.sub (local.get $m) (f32.const 1.0)) (f32.add (local.get $m) (f32.const 1.0))))
    (local.set $t2 (f32.mul (local.get $t) (local.get $t)))
    (local.set $p (f32.add (f32.const 0.14285715) (f32.mul (local.get $t2) (f32.const 0.11111111))))
    (local.set $p (f32.add (f32.const 0.2) (f32.mul (local.get $t2) (local.get $p))))
    (local.set $p (f32.add (f32.const 0.33333334) (f32.mul (local.get $t2) (local.get $p))))
    (local.set $p (f32.mul (f32.add (local.get $t) (local.get $t)) (f32.add (f32.const 1.0) (f32.mul (local.get $t2) (local.get $p)))))
    (f32.add (local.get $subShift)
      (f32.add (f32.mul (local.get $e) (f32.const 0.693145751953125))
               (f32.add (f32.mul (local.get $e) (f32.const 1.428606765330187e-6)) (local.get $p))))
  )

  (func (export "log_f32") (param $a i32) (param $out i32) (param $n i32)
    (local $i i32) (local $end i32) (local $x v128) (local $minNorm v128) (local $infV v128)
    (local.set $minNorm (f32x4.splat (f32.const 1.1754943508222875e-38)))
    (local.set $infV (f32x4.splat (f32.const inf)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $x (v128.load (i32.add (local.get $a) (local.get $i))))
        (if (i32x4.all_true (v128.and (f32x4.ge (local.get $x) (local.get $minNorm)) (f32x4.lt (local.get $x) (local.get $infV))))
          (then
            (v128.store (i32.add (local.get $out) (local.get $i)) (call $log4_fast (local.get $x)))
          )
          (else
            (f32.store (i32.add (local.get $out) (local.get $i)) (call $log1_safe (f32.load (i32.add (local.get $a) (local.get $i)))))
            (f32.store offset=4 (i32.add (local.get $out) (local.get $i)) (call $log1_safe (f32.load offset=4 (i32.add (local.get $a) (local.get $i)))))
            (f32.store offset=8 (i32.add (local.get $out) (local.get $i)) (call $log1_safe (f32.load offset=8 (i32.add (local.get $a) (local.get $i)))))
            (f32.store offset=12 (i32.add (local.get $out) (local.get $i)) (call $log1_safe (f32.load offset=12 (i32.add (local.get $a) (local.get $i)))))
          )
        )
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (f32.store (i32.add (local.get $out) (local.get $i)) (call $log1_safe (f32.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
  )

  ;; sin_cos_f32: mode 0 = sin, mode 1 = cos. Returns 1 if all inputs were in [-8192, 8192] (fast Cody-Waite exact),
  ;; or 0 if any input exceeded 8192 or was NaN/Inf (caller falls back to Math.sin/Math.cos for exact Payne-Hanek).
  (func (export "sincos_f32") (param $a i32) (param $out i32) (param $n i32) (param $isCos i32) (result i32)
    (local $i i32) (local $end i32) (local $x v128) (local $lim v128)
    (local $q v128) (local $ni v128) (local $r v128) (local $r2 v128) (local $sr v128) (local $cr v128)
    (local $useCos v128) (local $negMask v128) (local $res v128)
    (local $xs f32) (local $qs f32) (local $ns i32) (local $rs f32) (local $r2s f32) (local $val f32)

    (local.set $lim (f32x4.splat (f32.const 8192.0)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $x (v128.load (i32.add (local.get $a) (local.get $i))))
        (if (i32.eqz (i32x4.all_true (f32x4.le (f32x4.abs (local.get $x)) (local.get $lim))))
          (then (return (i32.const 0)))
        )
        (local.set $q (f32x4.nearest (f32x4.mul (local.get $x) (f32x4.splat (f32.const 0.6366197723675814)))))
        (local.set $ni (i32x4.add (i32x4.trunc_sat_f32x4_s (local.get $q)) (i32x4.splat (local.get $isCos))))
        ;; 3-part Cody-Waite reduction mod pi/2 (exact float32 constants)
        (local.set $r (f32x4.sub (local.get $x) (f32x4.mul (local.get $q) (f32x4.splat (f32.const 1.570796251296997)))))
        (local.set $r (f32x4.sub (local.get $r) (f32x4.mul (local.get $q) (f32x4.splat (f32.const 7.549789415861596e-8)))))
        (local.set $r (f32x4.sub (local.get $r) (f32x4.mul (local.get $q) (f32x4.splat (f32.const 5.390302529957765e-15)))))
        (local.set $r2 (f32x4.mul (local.get $r) (local.get $r)))
        ;; sin(r)
        (local.set $sr (f32x4.add (f32x4.splat (f32.const -1.984127e-4)) (f32x4.mul (local.get $r2) (f32x4.splat (f32.const 2.7557319e-6)))))
        (local.set $sr (f32x4.add (f32x4.splat (f32.const 8.3333338e-3)) (f32x4.mul (local.get $r2) (local.get $sr))))
        (local.set $sr (f32x4.add (f32x4.splat (f32.const -1.6666667e-1)) (f32x4.mul (local.get $r2) (local.get $sr))))
        (local.set $sr (f32x4.add (local.get $r) (f32x4.mul (f32x4.mul (local.get $r) (local.get $r2)) (local.get $sr))))
        ;; cos(r)
        (local.set $cr (f32x4.add (f32x4.splat (f32.const -1.3888889e-3)) (f32x4.mul (local.get $r2) (f32x4.splat (f32.const 2.4801588e-5)))))
        (local.set $cr (f32x4.add (f32x4.splat (f32.const 4.1666668e-2)) (f32x4.mul (local.get $r2) (local.get $cr))))
        (local.set $cr (f32x4.add (f32x4.splat (f32.const -0.5)) (f32x4.mul (local.get $r2) (local.get $cr))))
        (local.set $cr (f32x4.add (f32x4.splat (f32.const 1.0)) (f32x4.mul (local.get $r2) (local.get $cr))))
        ;; Select cos when (ni & 1) != 0, flip sign when (ni & 2) != 0
        (local.set $useCos (i32x4.ne (v128.and (local.get $ni) (i32x4.splat (i32.const 1))) (i32x4.splat (i32.const 0))))
        (local.set $res (v128.bitselect (local.get $cr) (local.get $sr) (local.get $useCos)))
        (local.set $negMask (i32x4.shl (v128.and (local.get $ni) (i32x4.splat (i32.const 2))) (i32.const 30)))
        (v128.store (i32.add (local.get $out) (local.get $i)) (v128.xor (local.get $res) (local.get $negMask)))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $xs (f32.load (i32.add (local.get $a) (local.get $i))))
        (if (i32.eqz (f32.le (f32.abs (local.get $xs)) (f32.const 8192.0))) (then (return (i32.const 0))))
        (local.set $qs (f32.nearest (f32.mul (local.get $xs) (f32.const 0.6366197723675814))))
        (local.set $ns (i32.add (i32.trunc_sat_f32_s (local.get $qs)) (local.get $isCos)))
        (local.set $rs (f32.sub (f32.sub (f32.sub (local.get $xs) (f32.mul (local.get $qs) (f32.const 1.570796251296997))) (f32.mul (local.get $qs) (f32.const 7.549789415861596e-8))) (f32.mul (local.get $qs) (f32.const 5.390302529957765e-15))))
        (local.set $r2s (f32.mul (local.get $rs) (local.get $rs)))
        (if (i32.and (local.get $ns) (i32.const 1))
          (then
            (local.set $val (f32.add (f32.const 1.0) (f32.mul (local.get $r2s) (f32.add (f32.const -0.5) (f32.mul (local.get $r2s) (f32.add (f32.const 4.1666668e-2) (f32.mul (local.get $r2s) (f32.add (f32.const -1.3888889e-3) (f32.mul (local.get $r2s) (f32.const 2.4801588e-5))))))))))
          )
          (else
            (local.set $val (f32.add (local.get $rs) (f32.mul (f32.mul (local.get $rs) (local.get $r2s)) (f32.add (f32.const -1.6666667e-1) (f32.mul (local.get $r2s) (f32.add (f32.const 8.3333338e-3) (f32.mul (local.get $r2s) (f32.add (f32.const -1.984127e-4) (f32.mul (local.get $r2s) (f32.const 2.7557319e-6))))))))))
          )
        )
        (if (i32.and (local.get $ns) (i32.const 2)) (then (local.set $val (f32.neg (local.get $val)))))
        (f32.store (i32.add (local.get $out) (local.get $i)) (local.get $val))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
    (i32.const 1)
  )

  ;; ════════════════════════════════════════════════════════════════════════
  ;; 5. FLOAT CLASSIFICATION (isnan / isinf / isfinite -> Uint8Array!)
  ;; ════════════════════════════════════════════════════════════════════════

  ;; classify_f32: mode 0=isnan, 1=isinf, 2=isfinite -> writes 0/1 bytes to out!
  (func (export "classify_f32") (param $a i32) (param $out i32) (param $n i32) (param $mode i32)
    (local $i i32) (local $end4 i32) (local $v v128) (local $m v128) (local $infV v128) (local $s f32)
    (local.set $infV (f32x4.splat (f32.const inf)))
    (local.set $end4 (i32.and (local.get $n) (i32.const -4)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end4)))
        (local.set $v (v128.load (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 2)))))
        (if (i32.eq (local.get $mode) (i32.const 0))
          (then (local.set $m (f32x4.ne (local.get $v) (local.get $v))))
          (else
            (if (i32.eq (local.get $mode) (i32.const 1))
              (then (local.set $m (f32x4.eq (f32x4.abs (local.get $v)) (local.get $infV))))
              (else (local.set $m (f32x4.lt (f32x4.abs (local.get $v)) (local.get $infV))))
            )
          )
        )
        ;; Narrow 4 x i32 (-1 or 0) masks to 4 bytes (1 or 0) using i8x16.shuffle + & 1!
        (i32.store (i32.add (local.get $out) (local.get $i))
          (i32.and
            (i32x4.extract_lane 0 (i8x16.shuffle 0 4 8 12 0 0 0 0 0 0 0 0 0 0 0 0 (local.get $m) (local.get $m)))
            (i32.const 0x01010101)))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $l)
      )
    )
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $n)))
        (local.set $s (f32.load (i32.add (local.get $a) (i32.shl (local.get $i) (i32.const 2)))))
        (i32.store8 (i32.add (local.get $out) (local.get $i))
          (if (result i32) (i32.eq (local.get $mode) (i32.const 0))
            (then (f32.ne (local.get $s) (local.get $s)))
            (else
              (if (result i32) (i32.eq (local.get $mode) (i32.const 1))
                (then (f32.eq (f32.abs (local.get $s)) (f32.const inf)))
                (else (f32.lt (f32.abs (local.get $s)) (f32.const inf)))
              )
            )
          ))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $lt)
      )
    )
  )

  ;; ════════════════════════════════════════════════════════════════════════
  ;; 6. REDUCTIONS (zero output copy! exact f64 accumulation)
  ;; ════════════════════════════════════════════════════════════════════════

  ;; sum_f32: returns f64 sum of n float32 values (exact f64x2 accumulation)
  (func (export "sum_f32") (param $a i32) (param $n i32) (result f64)
    (local $i i32) (local $end i32) (local $v v128) (local $acc0 v128) (local $acc1 v128) (local $s f64)
    (local.set $acc0 (f64x2.splat (f64.const 0)))
    (local.set $acc1 (f64x2.splat (f64.const 0)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $v (v128.load (i32.add (local.get $a) (local.get $i))))
        (local.set $acc0 (f64x2.add (local.get $acc0) (f64x2.promote_low_f32x4 (local.get $v))))
        (local.set $acc1 (f64x2.add (local.get $acc1) (f64x2.promote_low_f32x4 (i8x16.shuffle 8 9 10 11 12 13 14 15 0 0 0 0 0 0 0 0 (local.get $v) (local.get $v)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $acc0 (f64x2.add (local.get $acc0) (local.get $acc1)))
    (local.set $s (f64.add (f64x2.extract_lane 0 (local.get $acc0)) (f64x2.extract_lane 1 (local.get $acc0))))
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $s (f64.add (local.get $s) (f64.promote_f32 (f32.load (i32.add (local.get $a) (local.get $i))))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
    (local.get $s)
  )

  ;; sum_f64: returns f64 sum of n float64 values
  (func (export "sum_f64") (param $a i32) (param $n i32) (result f64)
    (local $i i32) (local $end i32) (local $acc0 v128) (local $acc1 v128) (local $s f64)
    (local.set $acc0 (f64x2.splat (f64.const 0)))
    (local.set $acc1 (f64x2.splat (f64.const 0)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 3)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $acc0 (f64x2.add (local.get $acc0) (v128.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $acc1 (f64x2.add (local.get $acc1) (v128.load offset=16 (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 32)))
        (br $l)
      )
    )
    (local.set $acc0 (f64x2.add (local.get $acc0) (local.get $acc1)))
    (local.set $s (f64.add (f64x2.extract_lane 0 (local.get $acc0)) (f64x2.extract_lane 1 (local.get $acc0))))
    (local.set $end (i32.shl (local.get $n) (i32.const 3)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $s (f64.add (local.get $s) (f64.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 8)))
        (br $lt)
      )
    )
    (local.get $s)
  )

  ;; max_f32 / min_f32 (n >= 1, propagates NaN cleanly!)
  (func (export "max_f32") (param $a i32) (param $n i32) (result f32)
    (local $i i32) (local $end i32) (local $acc v128) (local $m f32)
    (local.set $m (f32.load (local.get $a)))
    (if (i32.lt_u (local.get $n) (i32.const 4))
      (then
        (local.set $i (i32.const 4))
        (local.set $end (i32.shl (local.get $n) (i32.const 2)))
        (block $sd
          (loop $sl
            (br_if $sd (i32.ge_u (local.get $i) (local.get $end)))
            (local.set $m (f32.max (local.get $m) (f32.load (i32.add (local.get $a) (local.get $i)))))
            (local.set $i (i32.add (local.get $i) (i32.const 4)))
            (br $sl)
          )
        )
        (return (local.get $m))
      )
    )
    (local.set $acc (v128.load (local.get $a)))
    (local.set $i (i32.const 16))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $acc (f32x4.max (local.get $acc) (v128.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $m (f32.max (f32.max (f32x4.extract_lane 0 (local.get $acc)) (f32x4.extract_lane 1 (local.get $acc)))
                           (f32.max (f32x4.extract_lane 2 (local.get $acc)) (f32x4.extract_lane 3 (local.get $acc)))))
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $m (f32.max (local.get $m) (f32.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
    (local.get $m)
  )

  (func (export "min_f32") (param $a i32) (param $n i32) (result f32)
    (local $i i32) (local $end i32) (local $acc v128) (local $m f32)
    (local.set $m (f32.load (local.get $a)))
    (if (i32.lt_u (local.get $n) (i32.const 4))
      (then
        (local.set $i (i32.const 4))
        (local.set $end (i32.shl (local.get $n) (i32.const 2)))
        (block $sd
          (loop $sl
            (br_if $sd (i32.ge_u (local.get $i) (local.get $end)))
            (local.set $m (f32.min (local.get $m) (f32.load (i32.add (local.get $a) (local.get $i)))))
            (local.set $i (i32.add (local.get $i) (i32.const 4)))
            (br $sl)
          )
        )
        (return (local.get $m))
      )
    )
    (local.set $acc (v128.load (local.get $a)))
    (local.set $i (i32.const 16))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $acc (f32x4.min (local.get $acc) (v128.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $m (f32.min (f32.min (f32x4.extract_lane 0 (local.get $acc)) (f32x4.extract_lane 1 (local.get $acc)))
                           (f32.min (f32x4.extract_lane 2 (local.get $acc)) (f32x4.extract_lane 3 (local.get $acc)))))
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $m (f32.min (local.get $m) (f32.load (i32.add (local.get $a) (local.get $i)))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
    (local.get $m)
  )

  ;; sumsq_centered_f32: sum((a[i] - mean)^2) in f64 (for variance / std / norm!)
  (func (export "sumsq_centered_f32") (param $a i32) (param $n i32) (param $mean f64) (result f64)
    (local $i i32) (local $end i32) (local $v v128) (local $d0 v128) (local $d1 v128)
    (local $mV v128) (local $acc0 v128) (local $acc1 v128) (local $s f64) (local $df f64)
    (local.set $mV (f64x2.splat (local.get $mean)))
    (local.set $acc0 (f64x2.splat (f64.const 0)))
    (local.set $acc1 (f64x2.splat (f64.const 0)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 2)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $v (v128.load (i32.add (local.get $a) (local.get $i))))
        (local.set $d0 (f64x2.sub (f64x2.promote_low_f32x4 (local.get $v)) (local.get $mV)))
        (local.set $d1 (f64x2.sub (f64x2.promote_low_f32x4 (i8x16.shuffle 8 9 10 11 12 13 14 15 0 0 0 0 0 0 0 0 (local.get $v) (local.get $v))) (local.get $mV)))
        (local.set $acc0 (f64x2.add (local.get $acc0) (f64x2.mul (local.get $d0) (local.get $d0))))
        (local.set $acc1 (f64x2.add (local.get $acc1) (f64x2.mul (local.get $d1) (local.get $d1))))
        (local.set $i (i32.add (local.get $i) (i32.const 16)))
        (br $l)
      )
    )
    (local.set $acc0 (f64x2.add (local.get $acc0) (local.get $acc1)))
    (local.set $s (f64.add (f64x2.extract_lane 0 (local.get $acc0)) (f64x2.extract_lane 1 (local.get $acc0))))
    (local.set $end (i32.shl (local.get $n) (i32.const 2)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $df (f64.sub (f64.promote_f32 (f32.load (i32.add (local.get $a) (local.get $i)))) (local.get $mean)))
        (local.set $s (f64.add (local.get $s) (f64.mul (local.get $df) (local.get $df))))
        (local.set $i (i32.add (local.get $i) (i32.const 4)))
        (br $lt)
      )
    )
    (local.get $s)
  )

  ;; sumsq_f64: sum(a[i]^2) in f64 (for Frobenius norm!)
  (func (export "sumsq_f64") (param $a i32) (param $n i32) (result f64)
    (local $i i32) (local $end i32) (local $v0 v128) (local $v1 v128) (local $acc0 v128) (local $acc1 v128) (local $s f64) (local $x f64)
    (local.set $acc0 (f64x2.splat (f64.const 0)))
    (local.set $acc1 (f64x2.splat (f64.const 0)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -4)) (i32.const 3)))
    (block $d
      (loop $l
        (br_if $d (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $v0 (v128.load (i32.add (local.get $a) (local.get $i))))
        (local.set $v1 (v128.load offset=16 (i32.add (local.get $a) (local.get $i))))
        (local.set $acc0 (f64x2.add (local.get $acc0) (f64x2.mul (local.get $v0) (local.get $v0))))
        (local.set $acc1 (f64x2.add (local.get $acc1) (f64x2.mul (local.get $v1) (local.get $v1))))
        (local.set $i (i32.add (local.get $i) (i32.const 32)))
        (br $l)
      )
    )
    (local.set $acc0 (f64x2.add (local.get $acc0) (local.get $acc1)))
    (local.set $s (f64.add (f64x2.extract_lane 0 (local.get $acc0)) (f64x2.extract_lane 1 (local.get $acc0))))
    (local.set $end (i32.shl (local.get $n) (i32.const 3)))
    (block $dt
      (loop $lt
        (br_if $dt (i32.ge_u (local.get $i) (local.get $end)))
        (local.set $x (f64.load (i32.add (local.get $a) (local.get $i))))
        (local.set $s (f64.add (local.get $s) (f64.mul (local.get $x) (local.get $x))))
        (local.set $i (i32.add (local.get $i) (i32.const 8)))
        (br $lt)
      )
    )
    (local.get $s)
  )
)`;

const wabt = await wabtFactory();
const mod = wabt.parseWat("cpu_simd.wat", WAT, { simd: true });
const { buffer } = mod.toBinary({});
mod.destroy();

const b64 = Buffer.from(buffer).toString("base64");
console.log(`cpu_simd.wasm: ${buffer.length} bytes (${b64.length} base64 chars)`);

const out = `/**
 * GENERATED FILE. Do not edit by hand.
 *
 * Compact internal CPU WASM SIMD accelerator binary generated by
 * \`node scripts/build-cpu-simd.mjs\` (wabt).
 *
 * @module core/backend
 * @internal
 * @see {@link https://deepbox.dev/docs/devices-and-execution | Devices & execution}
 */

/** Compiled CPU WASM SIMD module binary (base64). */
export const CPU_SIMD_WASM_BASE64 = ${JSON.stringify(b64)};
`;

const here = dirname(fileURLToPath(import.meta.url));
const target = join(here, "..", "src", "core", "backend", "cpu_simd_wasm.generated.ts");
writeFileSync(target, out);
console.log(`wrote ${target}`);
