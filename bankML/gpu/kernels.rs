// SPDX-License-Identifier: MIT OR Apache-2.0
//! bankML's Q1_0 GPU kernels, assembled as SPIR-V by `spirv.rs`, and the on-card oracle that gates their use.
//!
//! Each kernel performs `q1_0::vec_dot_ref`'s float operations in the CPU's order, so its result has the CPU
//! kernel's bits, and therefore ggml's. Weights are repacked once on upload and activations per call; repacking
//! aligns the numbers without changing them.
//! Details: docs/modules/gpu.md.

use super::spirv::{dec, op, sc, Module, BUILTIN_GLOBAL_INVOCATION_ID, BUILTIN_LOCAL_INVOCATION_INDEX, GLSL_FMA};

/// Storage-buffer bindings of both Q1_0 kernels.
///
/// In order: weight scales (f32), weight bits (four u32 per block), activation scales (f32 per 32), activation
/// quants (i32 words of four i8), output (f32). Push constants: rows, blocks per row.
pub const Q1_0_BINDINGS: u32 = 5;
/// Invocations per workgroup.
pub const LOCAL_SIZE: u32 = 64;

/// The Q1_0 matrix–vector kernel, one invocation per output row; dispatch `ceil(rows / 64)` workgroups.
///
/// Per 128-weight block, four 32-element sub-blocks; per sub-block, eight lanes each sum ±q over four elements
/// exactly (an i8 −128 negates to −128, as in ggml); per lane `ab = d1·s` on the first sub-block and
/// `fma(d1, s, ab)` after; `acc = fma(d0, ab, acc)` through [`Module::fma_exact`]; then the horizontal sum
/// `(a0+a4 + a2+a6) + (a1+a5 + a3+a7)`.
pub fn q1_0_mat_vec() -> Vec<u32> {
    let mut m = Module::new();
    m.capability(1); // Shader
    let glsl = m.ext_import("GLSL.std.450");
    m.memory_model_glsl450();
    let void = m.ty(op::TYPE_VOID, &[]);
    let fn_ty = m.ty(op::TYPE_FUNCTION, &[void]);
    let tbool = m.ty(op::TYPE_BOOL, &[]);
    let u32t = m.ty(op::TYPE_INT, &[32, 0]);
    let i32t = m.ty(op::TYPE_INT, &[32, 1]);
    let f32t = m.ty(op::TYPE_FLOAT, &[32]);
    let v3u = m.ty(op::TYPE_VECTOR, &[u32t, 3]);
    // Storage buffers: `struct { T data[]; }` per element type.
    let buffer_ty = |m: &mut Module, elem: u32| {
        let arr = m.ty(op::TYPE_RUNTIME_ARRAY, &[elem]);
        m.decorate(arr, &[dec::ARRAY_STRIDE, 4]);
        let st = m.ty(op::TYPE_STRUCT, &[arr]);
        m.decorate(st, &[dec::BLOCK]);
        m.member_decorate(st, 0, &[dec::OFFSET, 0]);
        let p = m.ty(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, st]);
        let pe = m.ty(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, elem]);
        (p, pe)
    };
    let (p_sf, pe_f) = buffer_ty(&mut m, f32t);
    let (p_su, pe_u) = buffer_ty(&mut m, u32t);
    let (p_si, pe_i) = buffer_ty(&mut m, i32t);
    let bind = |m: &mut Module, p: u32, b: u32| {
        let v = m.global(p, sc::STORAGE_BUFFER);
        m.decorate(v, &[dec::DESCRIPTOR_SET, 0]);
        m.decorate(v, &[dec::BINDING, b]);
        v
    };
    let (wd, wbits, ad, aq, outb) = (bind(&mut m, p_sf, 0), bind(&mut m, p_su, 1), bind(&mut m, p_sf, 2), bind(&mut m, p_si, 3), bind(&mut m, p_sf, 4));
    // push constants { u32 rows; u32 nb; }
    let pc_st = m.ty(op::TYPE_STRUCT, &[u32t, u32t]);
    m.decorate(pc_st, &[dec::BLOCK]);
    m.member_decorate(pc_st, 0, &[dec::OFFSET, 0]);
    m.member_decorate(pc_st, 1, &[dec::OFFSET, 4]);
    let p_pc = m.ty(op::TYPE_POINTER, &[sc::PUSH_CONSTANT, pc_st]);
    let pe_pcu = m.ty(op::TYPE_POINTER, &[sc::PUSH_CONSTANT, u32t]);
    let pc = m.global(p_pc, sc::PUSH_CONSTANT);
    let p_in = m.ty(op::TYPE_POINTER, &[sc::INPUT, v3u]);
    let gid = m.global(p_in, sc::INPUT);
    m.decorate(gid, &[dec::BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
    let pf_f = m.ty(op::TYPE_POINTER, &[sc::FUNCTION, f32t]);
    let pf_u = m.ty(op::TYPE_POINTER, &[sc::FUNCTION, u32t]);
    let cu: Vec<u32> = (0..40).map(|v| m.const_u32(u32t, v)).collect();
    let ci0 = m.const_u32(i32t, 0);
    let ci_m128 = m.const_u32(i32t, (-128i32) as u32);
    let cf0 = m.const_u32(f32t, 0);
    let c_mask = m.const_u32(u32t, 0xFFFF_F000);

    let func = m.id();
    m.entry_point_compute(func, "main", &[gid], [LOCAL_SIZE, 1, 1]);
    m.stmt(op::FUNCTION, &[void, func, 0, fn_ty]);
    let (l_entry, l_work, l_head, l_check, l_body, l_cont, l_merge, l_end) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.label(l_entry);
    let acc: Vec<u32> = (0..8).map(|_| m.op(op::VARIABLE, pf_f, &[sc::FUNCTION])).collect();
    let ivar = m.op(op::VARIABLE, pf_u, &[sc::FUNCTION]);
    let g = m.op(op::LOAD, v3u, &[gid]);
    let r = m.op(op::COMPOSITE_EXTRACT, u32t, &[g, 0]);
    let prow = m.op(op::ACCESS_CHAIN, pe_pcu, &[pc, cu[0]]);
    let rows = m.op(op::LOAD, u32t, &[prow]);
    let pnb = m.op(op::ACCESS_CHAIN, pe_pcu, &[pc, cu[1]]);
    let nb = m.op(op::LOAD, u32t, &[pnb]);
    let inrange = m.op(op::U_LESS_THAN, tbool, &[r, rows]);
    m.stmt(op::SELECTION_MERGE, &[l_end, 0]);
    m.stmt(op::BRANCH_CONDITIONAL, &[inrange, l_work, l_end]);

    m.label(l_work);
    for &a in &acc {
        m.stmt(op::STORE, &[a, cf0]);
    }
    m.stmt(op::STORE, &[ivar, cu[0]]);
    m.stmt(op::BRANCH, &[l_head]);

    m.label(l_head);
    m.stmt(op::LOOP_MERGE, &[l_merge, l_cont, 0]);
    m.stmt(op::BRANCH, &[l_check]);

    m.label(l_check);
    let iv = m.op(op::LOAD, u32t, &[ivar]);
    let more = m.op(op::U_LESS_THAN, tbool, &[iv, nb]);
    m.stmt(op::BRANCH_CONDITIONAL, &[more, l_body, l_merge]);

    m.label(l_body);
    let rnb = m.op(op::I_MUL, u32t, &[r, nb]);
    let blk = m.op(op::I_ADD, u32t, &[rnb, iv]);
    let p = m.op(op::ACCESS_CHAIN, pe_f, &[wd, cu[0], blk]);
    let d0 = m.op(op::LOAD, f32t, &[p]);
    let blk4 = m.op(op::I_MUL, u32t, &[blk, cu[4]]);
    let iv4 = m.op(op::I_MUL, u32t, &[iv, cu[4]]);
    let mut ab = [0u32; 8];
    for k in 0..4u32 {
        let wi = m.op(op::I_ADD, u32t, &[blk4, cu[k as usize]]);
        let pw = m.op(op::ACCESS_CHAIN, pe_u, &[wbits, cu[0], wi]);
        let wword = m.op(op::LOAD, u32t, &[pw]);
        let ab_i = m.op(op::I_ADD, u32t, &[iv4, cu[k as usize]]);
        let pd = m.op(op::ACCESS_CHAIN, pe_f, &[ad, cu[0], ab_i]);
        let d1 = m.op(op::LOAD, f32t, &[pd]);
        let ab8 = m.op(op::I_MUL, u32t, &[ab_i, cu[8]]);
        for l in 0..8u32 {
            let qi = m.op(op::I_ADD, u32t, &[ab8, cu[l as usize]]);
            let pq = m.op(op::ACCESS_CHAIN, pe_i, &[aq, cu[0], qi]);
            let qword = m.op(op::LOAD, i32t, &[pq]);
            let mut s = ci0;
            for e in 0..4u32 {
                // Sign-extend byte e: shift it to the top, then arithmetic-shift it back down.
                let up = m.op(op::SHIFT_LEFT_LOGICAL, i32t, &[qword, cu[(24 - 8 * e) as usize]]);
                let q = m.op(op::SHIFT_RIGHT_ARITHMETIC, i32t, &[up, cu[24]]);
                let sh = m.op(op::SHIFT_RIGHT_LOGICAL, u32t, &[wword, cu[(4 * l + e) as usize]]);
                let bit = m.op(op::BITWISE_AND, u32t, &[sh, cu[1]]);
                let set = m.op(op::I_EQUAL, tbool, &[bit, cu[1]]);
                let neg = m.op(op::S_NEGATE, i32t, &[q]);
                let is_min = m.op(op::I_EQUAL, tbool, &[q, ci_m128]);
                let negw = m.op(op::SELECT, i32t, &[is_min, q, neg]);
                let term = m.op(op::SELECT, i32t, &[set, q, negw]);
                s = m.op(op::I_ADD, i32t, &[s, term]);
            }
            let sf = m.op(op::CONVERT_S_TO_F, f32t, &[s]);
            ab[l as usize] = if k == 0 {
                m.op(op::F_MUL, f32t, &[d1, sf])
            } else {
                m.op(op::EXT_INST, f32t, &[glsl, GLSL_FMA, d1, sf, ab[l as usize]])
            };
        }
    }
    for l in 0..8 {
        let a = m.op(op::LOAD, f32t, &[acc[l]]);
        // The outer product is inexact in f32 and a driver may not fuse `Fma`, so this FMA is built exactly.
        let n = m.fma_exact((f32t, u32t, tbool), d0, ab[l], a, c_mask, cu[1], cu[0], cf0);
        m.stmt(op::STORE, &[acc[l], n]);
    }
    m.stmt(op::BRANCH, &[l_cont]);

    m.label(l_cont);
    let iv2 = m.op(op::LOAD, u32t, &[ivar]);
    let inc = m.op(op::I_ADD, u32t, &[iv2, cu[1]]);
    m.stmt(op::STORE, &[ivar, inc]);
    m.stmt(op::BRANCH, &[l_head]);

    m.label(l_merge);
    let a: Vec<u32> = acc.iter().map(|&v| m.op(op::LOAD, f32t, &[v])).collect();
    let r4: Vec<u32> = (0..4).map(|i| m.op(op::F_ADD, f32t, &[a[i], a[i + 4]])).collect();
    let lo = m.op(op::F_ADD, f32t, &[r4[0], r4[2]]);
    let hi = m.op(op::F_ADD, f32t, &[r4[1], r4[3]]);
    let sum = m.op(op::F_ADD, f32t, &[lo, hi]);
    let po = m.op(op::ACCESS_CHAIN, pe_f, &[outb, cu[0], r]);
    m.stmt(op::STORE, &[po, sum]);
    m.stmt(op::BRANCH, &[l_end]);

    m.label(l_end);
    m.stmt(op::RETURN, &[]);
    m.stmt(op::FUNCTION_END, &[]);
    m.words()
}

/// The Q1_0 kernel with eight invocations per row; dispatch `ceil(rows · 8 / 64)` workgroups.
///
/// Each invocation runs one of the CPU kernel's accumulation lanes, whose chains over the blocks are independent
/// there too; a workgroup covers 8 rows. The lane sums meet in workgroup memory and lane 0 adds them in the CPU's
/// order, so the bits equal `q1_0_mat_vec`'s.
pub fn q1_0_mat_vec8() -> Vec<u32> {
    let mut m = Module::new();
    m.capability(1);
    let glsl = m.ext_import("GLSL.std.450");
    m.memory_model_glsl450();
    let void = m.ty(op::TYPE_VOID, &[]);
    let fn_ty = m.ty(op::TYPE_FUNCTION, &[void]);
    let tbool = m.ty(op::TYPE_BOOL, &[]);
    let u32t = m.ty(op::TYPE_INT, &[32, 0]);
    let i32t = m.ty(op::TYPE_INT, &[32, 1]);
    let f32t = m.ty(op::TYPE_FLOAT, &[32]);
    let v3u = m.ty(op::TYPE_VECTOR, &[u32t, 3]);
    let buffer_ty = |m: &mut Module, elem: u32| {
        let arr = m.ty(op::TYPE_RUNTIME_ARRAY, &[elem]);
        m.decorate(arr, &[dec::ARRAY_STRIDE, 4]);
        let st = m.ty(op::TYPE_STRUCT, &[arr]);
        m.decorate(st, &[dec::BLOCK]);
        m.member_decorate(st, 0, &[dec::OFFSET, 0]);
        (m.ty(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, st]), m.ty(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, elem]))
    };
    let (p_sf, pe_f) = buffer_ty(&mut m, f32t);
    let (p_su, pe_u) = buffer_ty(&mut m, u32t);
    let (p_si, pe_i) = buffer_ty(&mut m, i32t);
    let bind = |m: &mut Module, p: u32, b: u32| {
        let v = m.global(p, sc::STORAGE_BUFFER);
        m.decorate(v, &[dec::DESCRIPTOR_SET, 0]);
        m.decorate(v, &[dec::BINDING, b]);
        v
    };
    let (wd, wbits, ad, aq, outb) = (bind(&mut m, p_sf, 0), bind(&mut m, p_su, 1), bind(&mut m, p_sf, 2), bind(&mut m, p_si, 3), bind(&mut m, p_sf, 4));
    let pc_st = m.ty(op::TYPE_STRUCT, &[u32t, u32t]);
    m.decorate(pc_st, &[dec::BLOCK]);
    m.member_decorate(pc_st, 0, &[dec::OFFSET, 0]);
    m.member_decorate(pc_st, 1, &[dec::OFFSET, 4]);
    let p_pc = m.ty(op::TYPE_POINTER, &[sc::PUSH_CONSTANT, pc_st]);
    let pe_pcu = m.ty(op::TYPE_POINTER, &[sc::PUSH_CONSTANT, u32t]);
    let pc = m.global(p_pc, sc::PUSH_CONSTANT);
    let p_in3 = m.ty(op::TYPE_POINTER, &[sc::INPUT, v3u]);
    let p_in1 = m.ty(op::TYPE_POINTER, &[sc::INPUT, u32t]);
    let gid = m.global(p_in3, sc::INPUT);
    m.decorate(gid, &[dec::BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
    let lid = m.global(p_in1, sc::INPUT);
    m.decorate(lid, &[dec::BUILTIN, BUILTIN_LOCAL_INVOCATION_INDEX]);
    let cu: Vec<u32> = (0..40).map(|v| m.const_u32(u32t, v)).collect();
    let c64 = m.const_u32(u32t, LOCAL_SIZE);
    let c_sem = m.const_u32(u32t, 0x108); // AcquireRelease | WorkgroupMemory
    let shared_ty = m.ty(op::TYPE_ARRAY, &[f32t, c64]);
    let p_sh = m.ty(op::TYPE_POINTER, &[sc::WORKGROUP, shared_ty]);
    let pe_sh = m.ty(op::TYPE_POINTER, &[sc::WORKGROUP, f32t]);
    let shared = m.global(p_sh, sc::WORKGROUP);
    let pf_f = m.ty(op::TYPE_POINTER, &[sc::FUNCTION, f32t]);
    let pf_u = m.ty(op::TYPE_POINTER, &[sc::FUNCTION, u32t]);
    let ci0 = m.const_u32(i32t, 0);
    let ci_m128 = m.const_u32(i32t, (-128i32) as u32);
    let cf0 = m.const_u32(f32t, 0);
    let c_mask = m.const_u32(u32t, 0xFFFF_F000);

    let func = m.id();
    m.entry_point_compute(func, "main", &[gid, lid], [LOCAL_SIZE, 1, 1]);
    m.stmt(op::FUNCTION, &[void, func, 0, fn_ty]);
    let (l_entry, l_work, l_head, l_check, l_body, l_cont, l_merge, l_after, l_sum, l_end) =
        (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.label(l_entry);
    let acc = m.op(op::VARIABLE, pf_f, &[sc::FUNCTION]);
    let ivar = m.op(op::VARIABLE, pf_u, &[sc::FUNCTION]);
    let g = m.op(op::LOAD, v3u, &[gid]);
    let gx = m.op(op::COMPOSITE_EXTRACT, u32t, &[g, 0]);
    let r = m.op(op::SHIFT_RIGHT_LOGICAL, u32t, &[gx, cu[3]]);
    let lane = m.op(op::BITWISE_AND, u32t, &[gx, cu[7]]);
    let lane4 = m.op(op::I_MUL, u32t, &[lane, cu[4]]);
    let li = m.op(op::LOAD, u32t, &[lid]);
    let prow = m.op(op::ACCESS_CHAIN, pe_pcu, &[pc, cu[0]]);
    let rows = m.op(op::LOAD, u32t, &[prow]);
    let pnb = m.op(op::ACCESS_CHAIN, pe_pcu, &[pc, cu[1]]);
    let nb = m.op(op::LOAD, u32t, &[pnb]);
    let inrange = m.op(op::U_LESS_THAN, tbool, &[r, rows]);
    m.stmt(op::STORE, &[acc, cf0]);
    m.stmt(op::SELECTION_MERGE, &[l_after, 0]);
    m.stmt(op::BRANCH_CONDITIONAL, &[inrange, l_work, l_after]);

    m.label(l_work);
    m.stmt(op::STORE, &[ivar, cu[0]]);
    m.stmt(op::BRANCH, &[l_head]);
    m.label(l_head);
    m.stmt(op::LOOP_MERGE, &[l_merge, l_cont, 0]);
    m.stmt(op::BRANCH, &[l_check]);
    m.label(l_check);
    let iv = m.op(op::LOAD, u32t, &[ivar]);
    let more = m.op(op::U_LESS_THAN, tbool, &[iv, nb]);
    m.stmt(op::BRANCH_CONDITIONAL, &[more, l_body, l_merge]);

    m.label(l_body);
    let rnb = m.op(op::I_MUL, u32t, &[r, nb]);
    let blk = m.op(op::I_ADD, u32t, &[rnb, iv]);
    let p = m.op(op::ACCESS_CHAIN, pe_f, &[wd, cu[0], blk]);
    let d0 = m.op(op::LOAD, f32t, &[p]);
    let blk4 = m.op(op::I_MUL, u32t, &[blk, cu[4]]);
    let iv4 = m.op(op::I_MUL, u32t, &[iv, cu[4]]);
    let mut ab = 0u32;
    for k in 0..4u32 {
        let wi = m.op(op::I_ADD, u32t, &[blk4, cu[k as usize]]);
        let pw = m.op(op::ACCESS_CHAIN, pe_u, &[wbits, cu[0], wi]);
        let wword = m.op(op::LOAD, u32t, &[pw]);
        let ab_i = m.op(op::I_ADD, u32t, &[iv4, cu[k as usize]]);
        let pd = m.op(op::ACCESS_CHAIN, pe_f, &[ad, cu[0], ab_i]);
        let d1 = m.op(op::LOAD, f32t, &[pd]);
        let ab8 = m.op(op::I_MUL, u32t, &[ab_i, cu[8]]);
        let qi = m.op(op::I_ADD, u32t, &[ab8, lane]);
        let pq = m.op(op::ACCESS_CHAIN, pe_i, &[aq, cu[0], qi]);
        let qword = m.op(op::LOAD, i32t, &[pq]);
        let mut s = ci0;
        for e in 0..4u32 {
            let up = m.op(op::SHIFT_LEFT_LOGICAL, i32t, &[qword, cu[(24 - 8 * e) as usize]]);
            let q = m.op(op::SHIFT_RIGHT_ARITHMETIC, i32t, &[up, cu[24]]);
            let amt = m.op(op::I_ADD, u32t, &[lane4, cu[e as usize]]);
            let sh = m.op(op::SHIFT_RIGHT_LOGICAL, u32t, &[wword, amt]);
            let bit = m.op(op::BITWISE_AND, u32t, &[sh, cu[1]]);
            let set = m.op(op::I_EQUAL, tbool, &[bit, cu[1]]);
            let neg = m.op(op::S_NEGATE, i32t, &[q]);
            let is_min = m.op(op::I_EQUAL, tbool, &[q, ci_m128]);
            let negw = m.op(op::SELECT, i32t, &[is_min, q, neg]);
            let term = m.op(op::SELECT, i32t, &[set, q, negw]);
            s = m.op(op::I_ADD, i32t, &[s, term]);
        }
        let sf = m.op(op::CONVERT_S_TO_F, f32t, &[s]);
        ab = if k == 0 { m.op(op::F_MUL, f32t, &[d1, sf]) } else { m.op(op::EXT_INST, f32t, &[glsl, GLSL_FMA, d1, sf, ab]) };
    }
    let a = m.op(op::LOAD, f32t, &[acc]);
    let n = m.fma_exact((f32t, u32t, tbool), d0, ab, a, c_mask, cu[1], cu[0], cf0);
    m.stmt(op::STORE, &[acc, n]);
    m.stmt(op::BRANCH, &[l_cont]);
    m.label(l_cont);
    let iv2 = m.op(op::LOAD, u32t, &[ivar]);
    let inc = m.op(op::I_ADD, u32t, &[iv2, cu[1]]);
    m.stmt(op::STORE, &[ivar, inc]);
    m.stmt(op::BRANCH, &[l_head]);
    m.label(l_merge);
    m.stmt(op::BRANCH, &[l_after]);

    // Every invocation reaches the barrier (uniform control flow); lane 0 of each row sums in the CPU's order.
    m.label(l_after);
    let mine = m.op(op::LOAD, f32t, &[acc]);
    let ps = m.op(op::ACCESS_CHAIN, pe_sh, &[shared, li]);
    m.stmt(op::STORE, &[ps, mine]);
    m.stmt(op::CONTROL_BARRIER, &[cu[2], cu[2], c_sem]);
    let lane0 = m.op(op::I_EQUAL, tbool, &[lane, cu[0]]);
    let do_sum = m.op(op::LOGICAL_AND, tbool, &[lane0, inrange]);
    m.stmt(op::SELECTION_MERGE, &[l_end, 0]);
    m.stmt(op::BRANCH_CONDITIONAL, &[do_sum, l_sum, l_end]);
    m.label(l_sum);
    let v: Vec<u32> = (0..8usize).map(|j| {
        let ij = m.op(op::I_ADD, u32t, &[li, cu[j]]);
        let pj = m.op(op::ACCESS_CHAIN, pe_sh, &[shared, ij]);
        m.op(op::LOAD, f32t, &[pj])
    }).collect();
    let r4: Vec<u32> = (0..4).map(|i| m.op(op::F_ADD, f32t, &[v[i], v[i + 4]])).collect();
    let lo = m.op(op::F_ADD, f32t, &[r4[0], r4[2]]);
    let hi = m.op(op::F_ADD, f32t, &[r4[1], r4[3]]);
    let sum = m.op(op::F_ADD, f32t, &[lo, hi]);
    let po = m.op(op::ACCESS_CHAIN, pe_f, &[outb, cu[0], r]);
    m.stmt(op::STORE, &[po, sum]);
    m.stmt(op::BRANCH, &[l_end]);
    m.label(l_end);
    m.stmt(op::RETURN, &[]);
    m.stmt(op::FUNCTION_END, &[]);
    m.words()
}

/// The on-card oracle: both Q1_0 kernels against the CPU kernel, bit for bit, on seeded random data.
///
/// Run before a card is trusted (`bankml gpu --verify`, `Worker::open`). Returns one line per kernel and shape, or
/// `Err` naming the first row that differs.
pub fn verify_q1_0(gpu: &super::compute::Gpu) -> Result<Vec<String>, String> {
    use crate::q1_0::{mat_vec, Q8Act};
    let mut rng = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut lines = Vec::new();
    for (kname, spv, per_row) in [("q1_0_mat_vec", q1_0_mat_vec(), 1u32), ("q1_0_mat_vec8", q1_0_mat_vec8(), 8)] {
        let pipe = gpu.pipeline(&spv, Q1_0_BINDINGS, 8)?;
        // Two regimes: uniform data with a −128 quant (the wrapping negation), and layer-shaped data whose per-block
        // scales and magnitudes make the products inexact in f32, which exposes a driver that does not fuse `Fma`.
        for &(rows, n, real) in &[(1000usize, 512usize, false), (4096, 4096, false), (1024, 12288, false), (4096, 4096, true), (2048, 12288, true)] {
            let nb = n / 128;
            let w: Vec<u8> = (0..rows * nb).flat_map(|_| {
                let mut b = [0u8; 18];
                let d = if real { (1.0 + (next() % 1900) as f32) * 1e-5 * if next() & 1 == 1 { -1.0 } else { 1.0 } } else { ((next() % 2000) as f32 - 1000.0) * 1e-5 };
                b[..2].copy_from_slice(&crate::q1_0::f32_to_f16(d).to_le_bytes());
                b[2..].iter_mut().for_each(|x| *x = next() as u8);
                b
            }).collect();
            let mut x: Vec<f32> = (0..n).map(|i| {
                let v = ((next() % 20001) as f32 - 10000.0) * 1e-4;
                if real { v * (1.0 + (i / 32 % 7) as f32 * 0.37) * (0.05 + ((i / 32) * 2654435761 % 97) as f32 * 0.01) } else { v * 10.0 }
            }).collect();
            if !real {
                x[3] = -1e9;
            }
            let a = Q8Act::quantize(&x);
            let mut cpu = vec![0.0f32; rows];
            mat_vec(&w, rows, &a, &mut cpu);
            let (wd, wb) = pack_q1_0(&w, rows, n);
            let (ad, aq) = pack_act(&a);
            let bufs = [gpu.upload(&wd)?, gpu.upload(&wb)?, gpu.upload(&ad)?, gpu.upload(&aq)?, gpu.buffer(rows * 4)?];
            let t = std::time::Instant::now();
            gpu.run(&pipe, &bufs.iter().collect::<Vec<_>>(), &[rows as u32, nb as u32], (rows as u32 * per_row).div_ceil(LOCAL_SIZE))?;
            let dt = t.elapsed().as_secs_f64() * 1e3;
            let got = gpu.read_f32(&bufs[4], rows);
            for b in bufs {
                gpu.free(b);
            }
            if let Some(i) = got.iter().zip(&cpu).position(|(g, c)| g.to_bits() != c.to_bits()) {
                return Err(format!("{kname} {rows}×{n}: row {i} differs from the CPU kernel (gpu {:e}, cpu {:e})", got[i], cpu[i]));
            }
            lines.push(format!("{kname} {rows}×{n}{}: {rows} of {rows} rows bit-exact ({dt:.2} ms)", if real { " (layer-shaped)" } else { "" }));
        }
    }
    Ok(lines)
}

/// The ternary kernel against the CPU's ternary kernel (`q2_0::mat_vec`, bit-identical to `vec_dot_ref` and to ggml),
/// in the same two regimes as [`verify_q1_0`]: uniform data, and layer-shaped data whose products are inexact in f32.
/// Activations keep finite scales: the card never gets a product whose activation scale is not finite.
pub fn verify_q2_0(gpu: &super::compute::Gpu) -> Result<Vec<String>, String> {
    use crate::q2_0::{mat_vec, Q8Act2};
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut lines = Vec::new();
    let pipe = gpu.pipeline(&q2_0_mat_vec(), Q1_0_BINDINGS, 8)?;
    let pipe8 = gpu.pipeline(&q2_0_mat_vec8(), Q1_0_BINDINGS, 8)?;
    let pool = crate::par::Pool::new(std::thread::available_parallelism().map_or(1, |n| n.get()));
    for &(rows, n, real) in &[(1000usize, 512usize, false), (4096, 4096, false), (1024, 12288, false), (4096, 4096, true), (2048, 12288, true), (12288, 4096, true)] {
        let nb = n / 64;
        let w: Vec<u8> = (0..rows * nb).flat_map(|_| {
            let mut b = [0u8; 18];
            let d = if real { (1.0 + (next() % 1900) as f32) * 1e-5 * if next() & 1 == 1 { -1.0 } else { 1.0 } } else { ((next() % 2000) as f32 - 1000.0) * 1e-5 };
            b[..2].copy_from_slice(&crate::q1_0::f32_to_f16(d).to_le_bytes());
            b[2..].iter_mut().for_each(|x| *x = next() as u8);
            b
        }).collect();
        let x: Vec<f32> = (0..n).map(|i| {
            let v = ((next() % 20001) as f32 - 10000.0) * 1e-4;
            if real { v * (1.0 + (i / 32 % 7) as f32 * 0.37) * (0.05 + ((i / 32) * 2654435761 % 97) as f32 * 0.01) } else { v * 10.0 }
        }).collect();
        let mut q8 = vec![0u8; n / 32 * 34];
        crate::q1_0::quantize_row_q8_0(&x, &mut q8);
        let act = Q8Act2::from_q8_0(n, &q8);
        let mut cpu = vec![0.0f32; rows];
        mat_vec(&w, rows, &act, &mut cpu);
        // the CPU's own parallel path, timed for the comparison (and checked: the same bits)
        let mut fast = vec![0.0f32; rows];
        let t = std::time::Instant::now();
        crate::q2_0::mat_vec_par(&pool, &w, rows, &act, &mut fast);
        let cpu_ms = t.elapsed().as_secs_f64() * 1e3;
        if fast.iter().zip(&cpu).any(|(f, c)| f.to_bits() != c.to_bits()) {
            return Err(format!("q2_0 {rows}×{n}: the CPU's parallel path differs from its kernel"));
        }
        let (wd, wc) = pack_q2_0(&w, rows, n);
        let (ad, aq) = pack_act(&crate::q1_0::Q8Act::from_q8_0(n, &q8));
        let bufs = [gpu.upload(&wd)?, gpu.upload(&wc)?, gpu.upload(&ad)?, gpu.upload(&aq)?, gpu.buffer(rows * 4)?];
        let mut kernels = vec![("q2_0_mat_vec", &pipe, (rows as u32).div_ceil(LOCAL_SIZE))];
        if nb % 8 == 0 {
            kernels.push(("q2_0_mat_vec8", &pipe8, (rows as u32 * 8).div_ceil(LOCAL_SIZE)));
        }
        for (kname, p, groups) in kernels {
            gpu.write(&bufs[4], &vec![f32::NAN; rows]);
            let t = std::time::Instant::now();
            gpu.run(p, &bufs.iter().collect::<Vec<_>>(), &[rows as u32, nb as u32], groups)?;
            let dt = t.elapsed().as_secs_f64() * 1e3;
            let got = gpu.read_f32(&bufs[4], rows);
            if let Some(i) = got.iter().zip(&cpu).position(|(g, c)| g.to_bits() != c.to_bits()) {
                return Err(format!("{kname} {rows}×{n}: row {i} differs from the CPU kernel (gpu {:e}, cpu {:e})", got[i], cpu[i]));
            }
            lines.push(format!("{kname} {rows}×{n}{}: {rows} of {rows} rows bit-exact ({dt:.2} ms; the CPU's {cpu_ms:.2} ms)", if real { " (layer-shaped)" } else { "" }));
        }
        drop(bufs);
    }
    Ok(lines)
}

/// A Q1_0 matrix repacked for the kernels: per block, its scale as f32 (exact) and its 128 bits as four u32 words.
///
/// `w` holds `rows` rows of `n / 128` 18-byte blocks.
pub fn pack_q1_0(w: &[u8], rows: usize, n: usize) -> (Vec<f32>, Vec<u32>) {
    let nb = n / 128;
    let (mut d, mut bits) = (Vec::with_capacity(rows * nb), Vec::with_capacity(rows * nb * 4));
    for b in w[..rows * nb * 18].as_chunks::<18>().0.iter() {
        d.push(crate::q1_0::f16_to_f32(u16::from_le_bytes([b[0], b[1]])));
        bits.extend(b[2..18].as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    }
    (d, bits)
}

/// The ternary Q2_0 matrix–vector kernel (0.5.0), one invocation per output row; dispatch `ceil(rows / 64)`.
///
/// The same five bindings as the Q1_0 kernels: weight scales (f32 per 64-weight block), weight codes (four u32 per
/// block, 2 bits per weight, LSB first), activation scales (f32 per 32), activation quants (i32 words of four i8),
/// output (f32). Push constants: rows, blocks per row. It performs `q2_0::vec_dot_ref`'s float operations in its
/// order: per block, the two 32-element integer sums `s = Σ (code − 1)·q` (exact), `sumi = fma(d1₁, s₁, d1₀·s₀)`,
/// then `sumf = fma(d0, sumi, sumf)`. Here `d1·s` can need 25 bits (|s| < 2¹⁴, an f16 scale has 11), so unlike the
/// Q1_0 kernel's inner step both fused multiply-adds are built exactly ([`Module::fma_exact`]).
pub fn q2_0_mat_vec() -> Vec<u32> {
    let mut m = Module::new();
    m.capability(1); // Shader
    m.ext_import("GLSL.std.450");
    m.memory_model_glsl450();
    let void = m.ty(op::TYPE_VOID, &[]);
    let fn_ty = m.ty(op::TYPE_FUNCTION, &[void]);
    let tbool = m.ty(op::TYPE_BOOL, &[]);
    let u32t = m.ty(op::TYPE_INT, &[32, 0]);
    let i32t = m.ty(op::TYPE_INT, &[32, 1]);
    let f32t = m.ty(op::TYPE_FLOAT, &[32]);
    let v3u = m.ty(op::TYPE_VECTOR, &[u32t, 3]);
    let buffer_ty = |m: &mut Module, elem: u32| {
        let arr = m.ty(op::TYPE_RUNTIME_ARRAY, &[elem]);
        m.decorate(arr, &[dec::ARRAY_STRIDE, 4]);
        let st = m.ty(op::TYPE_STRUCT, &[arr]);
        m.decorate(st, &[dec::BLOCK]);
        m.member_decorate(st, 0, &[dec::OFFSET, 0]);
        let p = m.ty(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, st]);
        let pe = m.ty(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, elem]);
        (p, pe)
    };
    let (p_sf, pe_f) = buffer_ty(&mut m, f32t);
    let (p_su, pe_u) = buffer_ty(&mut m, u32t);
    let (p_si, pe_i) = buffer_ty(&mut m, i32t);
    let bind = |m: &mut Module, p: u32, b: u32| {
        let v = m.global(p, sc::STORAGE_BUFFER);
        m.decorate(v, &[dec::DESCRIPTOR_SET, 0]);
        m.decorate(v, &[dec::BINDING, b]);
        v
    };
    let (wd, wcodes, ad, aq, outb) = (bind(&mut m, p_sf, 0), bind(&mut m, p_su, 1), bind(&mut m, p_sf, 2), bind(&mut m, p_si, 3), bind(&mut m, p_sf, 4));
    let pc_st = m.ty(op::TYPE_STRUCT, &[u32t, u32t]);
    m.decorate(pc_st, &[dec::BLOCK]);
    m.member_decorate(pc_st, 0, &[dec::OFFSET, 0]);
    m.member_decorate(pc_st, 1, &[dec::OFFSET, 4]);
    let p_pc = m.ty(op::TYPE_POINTER, &[sc::PUSH_CONSTANT, pc_st]);
    let pe_pcu = m.ty(op::TYPE_POINTER, &[sc::PUSH_CONSTANT, u32t]);
    let pc = m.global(p_pc, sc::PUSH_CONSTANT);
    let p_in = m.ty(op::TYPE_POINTER, &[sc::INPUT, v3u]);
    let gid = m.global(p_in, sc::INPUT);
    m.decorate(gid, &[dec::BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
    let pf_f = m.ty(op::TYPE_POINTER, &[sc::FUNCTION, f32t]);
    let pf_u = m.ty(op::TYPE_POINTER, &[sc::FUNCTION, u32t]);
    let cu: Vec<u32> = (0..40).map(|v| m.const_u32(u32t, v)).collect();
    let ci0 = m.const_u32(i32t, 0);
    let ci1 = m.const_u32(i32t, 1);
    let cf0 = m.const_u32(f32t, 0);
    let c_mask = m.const_u32(u32t, 0xFFFF_F000);

    let func = m.id();
    m.entry_point_compute(func, "main", &[gid], [LOCAL_SIZE, 1, 1]);
    m.stmt(op::FUNCTION, &[void, func, 0, fn_ty]);
    let (l_entry, l_work, l_head, l_check, l_body, l_cont, l_merge, l_end) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.label(l_entry);
    let sumf = m.op(op::VARIABLE, pf_f, &[sc::FUNCTION]);
    let ivar = m.op(op::VARIABLE, pf_u, &[sc::FUNCTION]);
    let g = m.op(op::LOAD, v3u, &[gid]);
    let r = m.op(op::COMPOSITE_EXTRACT, u32t, &[g, 0]);
    let prow = m.op(op::ACCESS_CHAIN, pe_pcu, &[pc, cu[0]]);
    let rows = m.op(op::LOAD, u32t, &[prow]);
    let pnb = m.op(op::ACCESS_CHAIN, pe_pcu, &[pc, cu[1]]);
    let nb = m.op(op::LOAD, u32t, &[pnb]);
    let inrange = m.op(op::U_LESS_THAN, tbool, &[r, rows]);
    m.stmt(op::SELECTION_MERGE, &[l_end, 0]);
    m.stmt(op::BRANCH_CONDITIONAL, &[inrange, l_work, l_end]);

    m.label(l_work);
    m.stmt(op::STORE, &[sumf, cf0]);
    m.stmt(op::STORE, &[ivar, cu[0]]);
    m.stmt(op::BRANCH, &[l_head]);

    m.label(l_head);
    m.stmt(op::LOOP_MERGE, &[l_merge, l_cont, 0]);
    m.stmt(op::BRANCH, &[l_check]);

    m.label(l_check);
    let iv = m.op(op::LOAD, u32t, &[ivar]);
    let more = m.op(op::U_LESS_THAN, tbool, &[iv, nb]);
    m.stmt(op::BRANCH_CONDITIONAL, &[more, l_body, l_merge]);

    m.label(l_body);
    let rnb = m.op(op::I_MUL, u32t, &[r, nb]);
    let blk = m.op(op::I_ADD, u32t, &[rnb, iv]);
    let p = m.op(op::ACCESS_CHAIN, pe_f, &[wd, cu[0], blk]);
    let d0 = m.op(op::LOAD, f32t, &[p]);
    let blk4 = m.op(op::I_MUL, u32t, &[blk, cu[4]]);
    let iv2 = m.op(op::I_MUL, u32t, &[iv, cu[2]]);
    let mut sumi = cf0;
    for k in 0..2u32 {
        // the activation's q8 block 2·i + k, and the eight words of its 32 quants
        let ab_i = m.op(op::I_ADD, u32t, &[iv2, cu[k as usize]]);
        let pd = m.op(op::ACCESS_CHAIN, pe_f, &[ad, cu[0], ab_i]);
        let d1 = m.op(op::LOAD, f32t, &[pd]);
        let ab8 = m.op(op::I_MUL, u32t, &[ab_i, cu[8]]);
        let mut s = ci0;
        // the block's half k: two code words, sixteen 2-bit codes each
        for w in 0..2u32 {
            let wi = m.op(op::I_ADD, u32t, &[blk4, cu[(2 * k + w) as usize]]);
            let pw = m.op(op::ACCESS_CHAIN, pe_u, &[wcodes, cu[0], wi]);
            let cword = m.op(op::LOAD, u32t, &[pw]);
            for qwi in 0..4u32 {
                let qi = m.op(op::I_ADD, u32t, &[ab8, cu[(4 * w + qwi) as usize]]);
                let pq = m.op(op::ACCESS_CHAIN, pe_i, &[aq, cu[0], qi]);
                let qword = m.op(op::LOAD, i32t, &[pq]);
                for e in 0..4u32 {
                    let up = m.op(op::SHIFT_LEFT_LOGICAL, i32t, &[qword, cu[(24 - 8 * e) as usize]]);
                    let q = m.op(op::SHIFT_RIGHT_ARITHMETIC, i32t, &[up, cu[24]]);
                    let sh = m.op(op::SHIFT_RIGHT_LOGICAL, u32t, &[cword, cu[(2 * (4 * qwi + e)) as usize]]);
                    let code = m.op(op::BITWISE_AND, u32t, &[sh, cu[3]]);
                    let codei = m.op(op::BITCAST, i32t, &[code]);
                    let c = m.op(op::I_SUB, i32t, &[codei, ci1]);
                    let term = m.op(op::I_MUL, i32t, &[c, q]);
                    s = m.op(op::I_ADD, i32t, &[s, term]);
                }
            }
        }
        let sf = m.op(op::CONVERT_S_TO_F, f32t, &[s]);
        sumi = if k == 0 {
            // fma(d1, s, 0) is one rounding of the product
            m.op(op::F_MUL, f32t, &[d1, sf])
        } else {
            m.fma_exact((f32t, u32t, tbool), d1, sf, sumi, c_mask, cu[1], cu[0], cf0)
        };
    }
    let a = m.op(op::LOAD, f32t, &[sumf]);
    let n = m.fma_exact((f32t, u32t, tbool), d0, sumi, a, c_mask, cu[1], cu[0], cf0);
    m.stmt(op::STORE, &[sumf, n]);
    m.stmt(op::BRANCH, &[l_cont]);

    m.label(l_cont);
    let iv3 = m.op(op::LOAD, u32t, &[ivar]);
    let inc = m.op(op::I_ADD, u32t, &[iv3, cu[1]]);
    m.stmt(op::STORE, &[ivar, inc]);
    m.stmt(op::BRANCH, &[l_head]);

    m.label(l_merge);
    let total = m.op(op::LOAD, f32t, &[sumf]);
    let po = m.op(op::ACCESS_CHAIN, pe_f, &[outb, cu[0], r]);
    m.stmt(op::STORE, &[po, total]);
    m.stmt(op::BRANCH, &[l_end]);

    m.label(l_end);
    m.stmt(op::RETURN, &[]);
    m.stmt(op::FUNCTION_END, &[]);
    m.words()
}

/// The ternary kernel with eight invocations per row (0.4.97); dispatch `ceil(rows · 8 / 64)` workgroups, 8 rows each.
///
/// `q2_0::vec_dot_ref` is one chain over the blocks, `sumf = fma(d0, sumi, sumf)`, so it cannot be split into lanes
/// as the 1-bit kernel is. But each block's `sumi` (two exact integer sums of 32 products, then
/// `fma(d1₁, s₁, d1₀·s₀)`) depends on nothing else. Here, eight blocks at a time, invocation `lane` computes the
/// `sumi` of block `8c + lane`; after a barrier lane 0 folds the eight into the chain in order. The integer work, nearly
/// all of it, is spread over the lanes; the float operations and their order are the CPU's, so are the bits. Rows of a
/// multiple of 8 blocks (512 weights); other rows use [`q2_0_mat_vec`]. Every invocation reaches every barrier: a row
/// past the end reads the last row and writes nothing.
pub fn q2_0_mat_vec8() -> Vec<u32> {
    let mut m = Module::new();
    m.capability(1);
    m.ext_import("GLSL.std.450");
    m.memory_model_glsl450();
    let void = m.ty(op::TYPE_VOID, &[]);
    let fn_ty = m.ty(op::TYPE_FUNCTION, &[void]);
    let tbool = m.ty(op::TYPE_BOOL, &[]);
    let u32t = m.ty(op::TYPE_INT, &[32, 0]);
    let i32t = m.ty(op::TYPE_INT, &[32, 1]);
    let f32t = m.ty(op::TYPE_FLOAT, &[32]);
    let v3u = m.ty(op::TYPE_VECTOR, &[u32t, 3]);
    let buffer_ty = |m: &mut Module, elem: u32| {
        let arr = m.ty(op::TYPE_RUNTIME_ARRAY, &[elem]);
        m.decorate(arr, &[dec::ARRAY_STRIDE, 4]);
        let st = m.ty(op::TYPE_STRUCT, &[arr]);
        m.decorate(st, &[dec::BLOCK]);
        m.member_decorate(st, 0, &[dec::OFFSET, 0]);
        (m.ty(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, st]), m.ty(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, elem]))
    };
    let (p_sf, pe_f) = buffer_ty(&mut m, f32t);
    let (p_su, pe_u) = buffer_ty(&mut m, u32t);
    let (p_si, pe_i) = buffer_ty(&mut m, i32t);
    let bind = |m: &mut Module, p: u32, b: u32| {
        let v = m.global(p, sc::STORAGE_BUFFER);
        m.decorate(v, &[dec::DESCRIPTOR_SET, 0]);
        m.decorate(v, &[dec::BINDING, b]);
        v
    };
    let (wd, wcodes, ad, aq, outb) = (bind(&mut m, p_sf, 0), bind(&mut m, p_su, 1), bind(&mut m, p_sf, 2), bind(&mut m, p_si, 3), bind(&mut m, p_sf, 4));
    let pc_st = m.ty(op::TYPE_STRUCT, &[u32t, u32t]);
    m.decorate(pc_st, &[dec::BLOCK]);
    m.member_decorate(pc_st, 0, &[dec::OFFSET, 0]);
    m.member_decorate(pc_st, 1, &[dec::OFFSET, 4]);
    let p_pc = m.ty(op::TYPE_POINTER, &[sc::PUSH_CONSTANT, pc_st]);
    let pe_pcu = m.ty(op::TYPE_POINTER, &[sc::PUSH_CONSTANT, u32t]);
    let pc = m.global(p_pc, sc::PUSH_CONSTANT);
    let p_in3 = m.ty(op::TYPE_POINTER, &[sc::INPUT, v3u]);
    let p_in1 = m.ty(op::TYPE_POINTER, &[sc::INPUT, u32t]);
    let gid = m.global(p_in3, sc::INPUT);
    m.decorate(gid, &[dec::BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
    let lid = m.global(p_in1, sc::INPUT);
    m.decorate(lid, &[dec::BUILTIN, BUILTIN_LOCAL_INVOCATION_INDEX]);
    let cu: Vec<u32> = (0..40).map(|v| m.const_u32(u32t, v)).collect();
    let c64 = m.const_u32(u32t, LOCAL_SIZE);
    let c_sem = m.const_u32(u32t, 0x108); // AcquireRelease | WorkgroupMemory
    let shared_ty = m.ty(op::TYPE_ARRAY, &[f32t, c64]);
    let p_sh = m.ty(op::TYPE_POINTER, &[sc::WORKGROUP, shared_ty]);
    let pe_sh = m.ty(op::TYPE_POINTER, &[sc::WORKGROUP, f32t]);
    let shared = m.global(p_sh, sc::WORKGROUP);
    let pf_f = m.ty(op::TYPE_POINTER, &[sc::FUNCTION, f32t]);
    let pf_u = m.ty(op::TYPE_POINTER, &[sc::FUNCTION, u32t]);
    let ci0 = m.const_u32(i32t, 0);
    let ci1 = m.const_u32(i32t, 1);
    let cf0 = m.const_u32(f32t, 0);
    let c_mask = m.const_u32(u32t, 0xFFFF_F000);
    let fty = (f32t, u32t, tbool);

    let func = m.id();
    m.entry_point_compute(func, "main", &[gid, lid], [LOCAL_SIZE, 1, 1]);
    m.stmt(op::FUNCTION, &[void, func, 0, fn_ty]);
    let (l_entry, l_head, l_check, l_body, l_fold, l_folded, l_cont, l_merge, l_write, l_end) =
        (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.label(l_entry);
    let sumf = m.op(op::VARIABLE, pf_f, &[sc::FUNCTION]);
    let cvar = m.op(op::VARIABLE, pf_u, &[sc::FUNCTION]);
    let g = m.op(op::LOAD, v3u, &[gid]);
    let gx = m.op(op::COMPOSITE_EXTRACT, u32t, &[g, 0]);
    let r = m.op(op::SHIFT_RIGHT_LOGICAL, u32t, &[gx, cu[3]]);
    let lane = m.op(op::BITWISE_AND, u32t, &[gx, cu[7]]);
    let li = m.op(op::LOAD, u32t, &[lid]);
    let prow = m.op(op::ACCESS_CHAIN, pe_pcu, &[pc, cu[0]]);
    let rows = m.op(op::LOAD, u32t, &[prow]);
    let pnb = m.op(op::ACCESS_CHAIN, pe_pcu, &[pc, cu[1]]);
    let nb = m.op(op::LOAD, u32t, &[pnb]);
    let inrange = m.op(op::U_LESS_THAN, tbool, &[r, rows]);
    let last = m.op(op::I_SUB, u32t, &[rows, cu[1]]);
    let rc = m.op(op::SELECT, u32t, &[inrange, r, last]); // the row whose data is read
    let chunks = m.op(op::SHIFT_RIGHT_LOGICAL, u32t, &[nb, cu[3]]);
    let rnb = m.op(op::I_MUL, u32t, &[rc, nb]);
    let lane0 = m.op(op::I_EQUAL, tbool, &[lane, cu[0]]);
    let li0 = m.op(op::I_SUB, u32t, &[li, lane]); // this row's first slot in workgroup memory
    m.stmt(op::STORE, &[sumf, cf0]);
    m.stmt(op::STORE, &[cvar, cu[0]]);
    m.stmt(op::BRANCH, &[l_head]);

    m.label(l_head);
    m.stmt(op::LOOP_MERGE, &[l_merge, l_cont, 0]);
    m.stmt(op::BRANCH, &[l_check]);
    m.label(l_check);
    let cv = m.op(op::LOAD, u32t, &[cvar]);
    let more = m.op(op::U_LESS_THAN, tbool, &[cv, chunks]);
    m.stmt(op::BRANCH_CONDITIONAL, &[more, l_body, l_merge]);

    m.label(l_body);
    // this lane's block: 8c + lane, its sumi exactly as q2_0_mat_vec computes it
    let c8 = m.op(op::I_MUL, u32t, &[cv, cu[8]]);
    let iv = m.op(op::I_ADD, u32t, &[c8, lane]);
    let blk = m.op(op::I_ADD, u32t, &[rnb, iv]);
    let blk4 = m.op(op::I_MUL, u32t, &[blk, cu[4]]);
    let iv2 = m.op(op::I_MUL, u32t, &[iv, cu[2]]);
    let mut sumi = cf0;
    for k in 0..2u32 {
        let ab_i = m.op(op::I_ADD, u32t, &[iv2, cu[k as usize]]);
        let pd = m.op(op::ACCESS_CHAIN, pe_f, &[ad, cu[0], ab_i]);
        let d1 = m.op(op::LOAD, f32t, &[pd]);
        let ab8 = m.op(op::I_MUL, u32t, &[ab_i, cu[8]]);
        let mut sacc = ci0;
        for w in 0..2u32 {
            let wi = m.op(op::I_ADD, u32t, &[blk4, cu[(2 * k + w) as usize]]);
            let pw = m.op(op::ACCESS_CHAIN, pe_u, &[wcodes, cu[0], wi]);
            let cword = m.op(op::LOAD, u32t, &[pw]);
            for qwi in 0..4u32 {
                let qi = m.op(op::I_ADD, u32t, &[ab8, cu[(4 * w + qwi) as usize]]);
                let pq = m.op(op::ACCESS_CHAIN, pe_i, &[aq, cu[0], qi]);
                let qword = m.op(op::LOAD, i32t, &[pq]);
                for e in 0..4u32 {
                    let up = m.op(op::SHIFT_LEFT_LOGICAL, i32t, &[qword, cu[(24 - 8 * e) as usize]]);
                    let q = m.op(op::SHIFT_RIGHT_ARITHMETIC, i32t, &[up, cu[24]]);
                    let sh = m.op(op::SHIFT_RIGHT_LOGICAL, u32t, &[cword, cu[(2 * (4 * qwi + e)) as usize]]);
                    let code = m.op(op::BITWISE_AND, u32t, &[sh, cu[3]]);
                    let codei = m.op(op::BITCAST, i32t, &[code]);
                    let c = m.op(op::I_SUB, i32t, &[codei, ci1]);
                    let term = m.op(op::I_MUL, i32t, &[c, q]);
                    sacc = m.op(op::I_ADD, i32t, &[sacc, term]);
                }
            }
        }
        let sf = m.op(op::CONVERT_S_TO_F, f32t, &[sacc]);
        sumi = if k == 0 { m.op(op::F_MUL, f32t, &[d1, sf]) } else { m.fma_exact(fty, d1, sf, sumi, c_mask, cu[1], cu[0], cf0) };
    }
    let ps = m.op(op::ACCESS_CHAIN, pe_sh, &[shared, li]);
    m.stmt(op::STORE, &[ps, sumi]);
    m.stmt(op::CONTROL_BARRIER, &[cu[2], cu[2], c_sem]);
    m.stmt(op::SELECTION_MERGE, &[l_folded, 0]);
    m.stmt(op::BRANCH_CONDITIONAL, &[lane0, l_fold, l_folded]);
    m.label(l_fold);
    // lane 0 folds the eight blocks into the row's chain, in block order: sumf = fma(d0, sumi, sumf)
    let mut acc = m.op(op::LOAD, f32t, &[sumf]);
    let blk0 = m.op(op::I_ADD, u32t, &[rnb, c8]);
    for j in 0..8usize {
        let bj = m.op(op::I_ADD, u32t, &[blk0, cu[j]]);
        let pd0 = m.op(op::ACCESS_CHAIN, pe_f, &[wd, cu[0], bj]);
        let d0 = m.op(op::LOAD, f32t, &[pd0]);
        let sj = m.op(op::I_ADD, u32t, &[li0, cu[j]]);
        let psj = m.op(op::ACCESS_CHAIN, pe_sh, &[shared, sj]);
        let si = m.op(op::LOAD, f32t, &[psj]);
        acc = m.fma_exact(fty, d0, si, acc, c_mask, cu[1], cu[0], cf0);
    }
    m.stmt(op::STORE, &[sumf, acc]);
    m.stmt(op::BRANCH, &[l_folded]);
    m.label(l_folded);
    // the slots are read before the next chunk writes them
    m.stmt(op::CONTROL_BARRIER, &[cu[2], cu[2], c_sem]);
    m.stmt(op::BRANCH, &[l_cont]);
    m.label(l_cont);
    let cv2 = m.op(op::LOAD, u32t, &[cvar]);
    let inc = m.op(op::I_ADD, u32t, &[cv2, cu[1]]);
    m.stmt(op::STORE, &[cvar, inc]);
    m.stmt(op::BRANCH, &[l_head]);

    m.label(l_merge);
    let do_write = m.op(op::LOGICAL_AND, tbool, &[lane0, inrange]);
    m.stmt(op::SELECTION_MERGE, &[l_end, 0]);
    m.stmt(op::BRANCH_CONDITIONAL, &[do_write, l_write, l_end]);
    m.label(l_write);
    let total = m.op(op::LOAD, f32t, &[sumf]);
    let po = m.op(op::ACCESS_CHAIN, pe_f, &[outb, cu[0], r]);
    m.stmt(op::STORE, &[po, total]);
    m.stmt(op::BRANCH, &[l_end]);
    m.label(l_end);
    m.stmt(op::RETURN, &[]);
    m.stmt(op::FUNCTION_END, &[]);
    m.words()
}

/// Q2_0 rows repacked for [`q2_0_mat_vec`]: each 64-weight block's scale as f32, its 16 code bytes as four u32.
pub fn pack_q2_0(w: &[u8], rows: usize, n: usize) -> (Vec<f32>, Vec<u32>) {
    let nb = n / 64;
    let (mut d, mut codes) = (Vec::with_capacity(rows * nb), Vec::with_capacity(rows * nb * 4));
    for b in w[..rows * nb * 18].as_chunks::<18>().0.iter() {
        d.push(crate::q1_0::f16_to_f32(u16::from_le_bytes([b[0], b[1]])));
        codes.extend(b[2..18].as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    }
    (d, codes)
}

/// A q8_0 activation repacked for the kernels: its f32 scales and its quants four to a word.
pub fn pack_act(a: &crate::q1_0::Q8Act) -> (Vec<f32>, Vec<i32>) {
    let q: Vec<i32> = a.qs().as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8])).collect();
    (a.d().to_vec(), q)
}

/// The F16 kernel's bindings: weights (u32 words, two f16 each, little end first), activation (f32), output (f32).
pub const F16_BINDINGS: u32 = 3;

/// The F16 matrix–vector kernel (0.4.94, for 0.5.0), one invocation per output row; dispatch `ceil(rows / 64)`.
///
/// It performs [`crate::f16::vec_dot_ref`]'s float operations in its order, for rows of a multiple of 32: four 8-lane
/// accumulators stepping 32 weights at a time, reduced `(a0 + a2) + (a1 + a3)`, then low half + high half, then
/// `(t0 + t1) + (t2 + t3)`. With no tail the reference's f64 step is the identity. Both factors are f16 (11
/// significant bits), so each product is exact in f32 and a multiply then an add is the fused multiply-add's bits,
/// fused by the driver or not: the hazard RADV taught (`fma_exact`) does not arise here.
///
/// The f16 weights are widened with integer operations, not the driver's half-float unpack, so a card that flushes
/// f16 subnormals cannot change a bit; the activation arrives already widened (exact, on the CPU). Push constants:
/// rows, and 32-weight steps per row.
pub fn f16_mat_vec() -> Vec<u32> {
    let mut m = Module::new();
    m.capability(1); // Shader
    m.ext_import("GLSL.std.450");
    m.memory_model_glsl450();
    let void = m.ty(op::TYPE_VOID, &[]);
    let fn_ty = m.ty(op::TYPE_FUNCTION, &[void]);
    let tbool = m.ty(op::TYPE_BOOL, &[]);
    let u32t = m.ty(op::TYPE_INT, &[32, 0]);
    let f32t = m.ty(op::TYPE_FLOAT, &[32]);
    let v3u = m.ty(op::TYPE_VECTOR, &[u32t, 3]);
    let buffer_ty = |m: &mut Module, elem: u32| {
        let arr = m.ty(op::TYPE_RUNTIME_ARRAY, &[elem]);
        m.decorate(arr, &[dec::ARRAY_STRIDE, 4]);
        let st = m.ty(op::TYPE_STRUCT, &[arr]);
        m.decorate(st, &[dec::BLOCK]);
        m.member_decorate(st, 0, &[dec::OFFSET, 0]);
        let p = m.ty(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, st]);
        let pe = m.ty(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, elem]);
        (p, pe)
    };
    let (p_sf, pe_f) = buffer_ty(&mut m, f32t);
    let (p_su, pe_u) = buffer_ty(&mut m, u32t);
    let bind = |m: &mut Module, p: u32, b: u32| {
        let v = m.global(p, sc::STORAGE_BUFFER);
        m.decorate(v, &[dec::DESCRIPTOR_SET, 0]);
        m.decorate(v, &[dec::BINDING, b]);
        v
    };
    let (wts, act, outb) = (bind(&mut m, p_su, 0), bind(&mut m, p_sf, 1), bind(&mut m, p_sf, 2));
    let pc_st = m.ty(op::TYPE_STRUCT, &[u32t, u32t]);
    m.decorate(pc_st, &[dec::BLOCK]);
    m.member_decorate(pc_st, 0, &[dec::OFFSET, 0]);
    m.member_decorate(pc_st, 1, &[dec::OFFSET, 4]);
    let p_pc = m.ty(op::TYPE_POINTER, &[sc::PUSH_CONSTANT, pc_st]);
    let pe_pcu = m.ty(op::TYPE_POINTER, &[sc::PUSH_CONSTANT, u32t]);
    let pc = m.global(p_pc, sc::PUSH_CONSTANT);
    let p_in = m.ty(op::TYPE_POINTER, &[sc::INPUT, v3u]);
    let gid = m.global(p_in, sc::INPUT);
    m.decorate(gid, &[dec::BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
    let pf_f = m.ty(op::TYPE_POINTER, &[sc::FUNCTION, f32t]);
    let pf_u = m.ty(op::TYPE_POINTER, &[sc::FUNCTION, u32t]);
    let cu: Vec<u32> = (0..33).map(|v| m.const_u32(u32t, v)).collect();
    let cf0 = m.const_u32(f32t, 0);
    let (c_ffff, c_8000, c_1f, c_3ff, c_112, c_inf) =
        (m.const_u32(u32t, 0xFFFF), m.const_u32(u32t, 0x8000), m.const_u32(u32t, 0x1F), m.const_u32(u32t, 0x3FF), m.const_u32(u32t, 112), m.const_u32(u32t, 0x7F80_0000));
    let c_2m24 = m.const_u32(f32t, 0x3380_0000); // 2⁻²⁴, an f16 subnormal's unit

    // f16 bits (in the low 16 of a u32) to the f32 of the same value, exactly: normal, subnormal or zero, inf or NaN
    let widen = |m: &mut Module, h: u32| {
        let s0 = m.op(op::BITWISE_AND, u32t, &[h, c_8000]);
        let sign = m.op(op::SHIFT_LEFT_LOGICAL, u32t, &[s0, cu[16]]);
        let e0 = m.op(op::SHIFT_RIGHT_LOGICAL, u32t, &[h, cu[10]]);
        let e = m.op(op::BITWISE_AND, u32t, &[e0, c_1f]);
        let man = m.op(op::BITWISE_AND, u32t, &[h, c_3ff]);
        let m13 = m.op(op::SHIFT_LEFT_LOGICAL, u32t, &[man, cu[13]]);
        let eb = m.op(op::I_ADD, u32t, &[e, c_112]);
        let e23 = m.op(op::SHIFT_LEFT_LOGICAL, u32t, &[eb, cu[23]]);
        let n0 = m.op(op::BITWISE_OR, u32t, &[sign, e23]);
        let normal = m.op(op::BITWISE_OR, u32t, &[n0, m13]);
        let i0 = m.op(op::BITWISE_OR, u32t, &[sign, c_inf]);
        let infnan = m.op(op::BITWISE_OR, u32t, &[i0, m13]);
        // a subnormal is its mantissa times 2⁻²⁴: an integer below 1024 and a power of two, so exact in f32
        let mf = m.op(op::CONVERT_U_TO_F, f32t, &[man]);
        let sub = m.op(op::F_MUL, f32t, &[mf, c_2m24]);
        let subb = m.op(op::BITCAST, u32t, &[sub]);
        let subnormal = m.op(op::BITWISE_OR, u32t, &[subb, sign]);
        let is0 = m.op(op::I_EQUAL, tbool, &[e, cu[0]]);
        let is31 = m.op(op::I_EQUAL, tbool, &[e, c_1f]);
        let a = m.op(op::SELECT, u32t, &[is31, infnan, normal]);
        let b = m.op(op::SELECT, u32t, &[is0, subnormal, a]);
        m.op(op::BITCAST, f32t, &[b])
    };

    let func = m.id();
    m.entry_point_compute(func, "main", &[gid], [LOCAL_SIZE, 1, 1]);
    m.stmt(op::FUNCTION, &[void, func, 0, fn_ty]);
    let (l_entry, l_work, l_head, l_check, l_body, l_cont, l_merge, l_end) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.label(l_entry);
    // the 32 lanes: accumulator j·8 + l is ggml's acc[j], lane l
    let acc: Vec<u32> = (0..32).map(|_| m.op(op::VARIABLE, pf_f, &[sc::FUNCTION])).collect();
    let svar = m.op(op::VARIABLE, pf_u, &[sc::FUNCTION]);
    let g = m.op(op::LOAD, v3u, &[gid]);
    let r = m.op(op::COMPOSITE_EXTRACT, u32t, &[g, 0]);
    let prow = m.op(op::ACCESS_CHAIN, pe_pcu, &[pc, cu[0]]);
    let rows = m.op(op::LOAD, u32t, &[prow]);
    let pst = m.op(op::ACCESS_CHAIN, pe_pcu, &[pc, cu[1]]);
    let steps = m.op(op::LOAD, u32t, &[pst]);
    let inrange = m.op(op::U_LESS_THAN, tbool, &[r, rows]);
    m.stmt(op::SELECTION_MERGE, &[l_end, 0]);
    m.stmt(op::BRANCH_CONDITIONAL, &[inrange, l_work, l_end]);

    m.label(l_work);
    for &a in &acc {
        m.stmt(op::STORE, &[a, cf0]);
    }
    m.stmt(op::STORE, &[svar, cu[0]]);
    let wpr = m.op(op::I_MUL, u32t, &[steps, cu[16]]);
    let row0 = m.op(op::I_MUL, u32t, &[r, wpr]);
    m.stmt(op::BRANCH, &[l_head]);

    m.label(l_head);
    m.stmt(op::LOOP_MERGE, &[l_merge, l_cont, 0]);
    m.stmt(op::BRANCH, &[l_check]);

    m.label(l_check);
    let sv = m.op(op::LOAD, u32t, &[svar]);
    let more = m.op(op::U_LESS_THAN, tbool, &[sv, steps]);
    m.stmt(op::BRANCH_CONDITIONAL, &[more, l_body, l_merge]);

    m.label(l_body);
    let s16 = m.op(op::I_MUL, u32t, &[sv, cu[16]]);
    let wbase = m.op(op::I_ADD, u32t, &[row0, s16]);
    let abase = m.op(op::I_MUL, u32t, &[sv, cu[32]]);
    for q in 0..16usize {
        let wi = m.op(op::I_ADD, u32t, &[wbase, cu[q]]);
        let pw = m.op(op::ACCESS_CHAIN, pe_u, &[wts, cu[0], wi]);
        let word = m.op(op::LOAD, u32t, &[pw]);
        let lo = m.op(op::BITWISE_AND, u32t, &[word, c_ffff]);
        let hi = m.op(op::SHIFT_RIGHT_LOGICAL, u32t, &[word, cu[16]]);
        for (half, h) in [(0usize, lo), (1, hi)] {
            let k = 2 * q + half;
            let wv = widen(&mut m, h);
            let ai = m.op(op::I_ADD, u32t, &[abase, cu[k]]);
            let pa = m.op(op::ACCESS_CHAIN, pe_f, &[act, cu[0], ai]);
            let av = m.op(op::LOAD, f32t, &[pa]);
            // exact product, one rounding in the add: fma's bits
            let prod = m.op(op::F_MUL, f32t, &[wv, av]);
            let a = m.op(op::LOAD, f32t, &[acc[k]]);
            let n = m.op(op::F_ADD, f32t, &[a, prod]);
            m.stmt(op::STORE, &[acc[k], n]);
        }
    }
    m.stmt(op::BRANCH, &[l_cont]);

    m.label(l_cont);
    let sv2 = m.op(op::LOAD, u32t, &[svar]);
    let inc = m.op(op::I_ADD, u32t, &[sv2, cu[1]]);
    m.stmt(op::STORE, &[svar, inc]);
    m.stmt(op::BRANCH, &[l_head]);

    m.label(l_merge);
    let a: Vec<u32> = acc.iter().map(|&v| m.op(op::LOAD, f32t, &[v])).collect();
    // (acc0 + acc2) + (acc1 + acc3) per lane, low half + high half, then (t0 + t1) + (t2 + t3)
    let rl: Vec<u32> = (0..8)
        .map(|l| {
            let x = m.op(op::F_ADD, f32t, &[a[l], a[16 + l]]);
            let y = m.op(op::F_ADD, f32t, &[a[8 + l], a[24 + l]]);
            m.op(op::F_ADD, f32t, &[x, y])
        })
        .collect();
    let t: Vec<u32> = (0..4).map(|l| m.op(op::F_ADD, f32t, &[rl[l], rl[l + 4]])).collect();
    let t01 = m.op(op::F_ADD, f32t, &[t[0], t[1]]);
    let t23 = m.op(op::F_ADD, f32t, &[t[2], t[3]]);
    let total = m.op(op::F_ADD, f32t, &[t01, t23]);
    let po = m.op(op::ACCESS_CHAIN, pe_f, &[outb, cu[0], r]);
    m.stmt(op::STORE, &[po, total]);
    m.stmt(op::BRANCH, &[l_end]);

    m.label(l_end);
    m.stmt(op::RETURN, &[]);
    m.stmt(op::FUNCTION_END, &[]);
    m.words()
}

/// The F16 kernel with 32 invocations per row (0.4.96); dispatch `ceil(rows · 32 / 64)` workgroups, two rows each.
///
/// ggml's 32 accumulators are independent chains: accumulator `j·8 + l` sums the products at `k ≡ 8j + l (mod 32)`.
/// Here invocation `lane` runs chain `lane` over weights `lane, lane + 32, …`, so neighbouring invocations read
/// neighbouring weights (coalesced, where [`f16_mat_vec`] has each invocation walk its own row). The 32 sums meet in
/// workgroup memory and lane 0 adds them in ggml's tree: the bits are [`f16_mat_vec`]'s and `f16::vec_dot_ref`'s.
pub fn f16_mat_vec32() -> Vec<u32> {
    let mut m = Module::new();
    m.capability(1);
    m.ext_import("GLSL.std.450");
    m.memory_model_glsl450();
    let void = m.ty(op::TYPE_VOID, &[]);
    let fn_ty = m.ty(op::TYPE_FUNCTION, &[void]);
    let tbool = m.ty(op::TYPE_BOOL, &[]);
    let u32t = m.ty(op::TYPE_INT, &[32, 0]);
    let f32t = m.ty(op::TYPE_FLOAT, &[32]);
    let v3u = m.ty(op::TYPE_VECTOR, &[u32t, 3]);
    let buffer_ty = |m: &mut Module, elem: u32| {
        let arr = m.ty(op::TYPE_RUNTIME_ARRAY, &[elem]);
        m.decorate(arr, &[dec::ARRAY_STRIDE, 4]);
        let st = m.ty(op::TYPE_STRUCT, &[arr]);
        m.decorate(st, &[dec::BLOCK]);
        m.member_decorate(st, 0, &[dec::OFFSET, 0]);
        (m.ty(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, st]), m.ty(op::TYPE_POINTER, &[sc::STORAGE_BUFFER, elem]))
    };
    let (p_sf, pe_f) = buffer_ty(&mut m, f32t);
    let (p_su, pe_u) = buffer_ty(&mut m, u32t);
    let bind = |m: &mut Module, p: u32, b: u32| {
        let v = m.global(p, sc::STORAGE_BUFFER);
        m.decorate(v, &[dec::DESCRIPTOR_SET, 0]);
        m.decorate(v, &[dec::BINDING, b]);
        v
    };
    let (wts, act, outb) = (bind(&mut m, p_su, 0), bind(&mut m, p_sf, 1), bind(&mut m, p_sf, 2));
    let pc_st = m.ty(op::TYPE_STRUCT, &[u32t, u32t]);
    m.decorate(pc_st, &[dec::BLOCK]);
    m.member_decorate(pc_st, 0, &[dec::OFFSET, 0]);
    m.member_decorate(pc_st, 1, &[dec::OFFSET, 4]);
    let p_pc = m.ty(op::TYPE_POINTER, &[sc::PUSH_CONSTANT, pc_st]);
    let pe_pcu = m.ty(op::TYPE_POINTER, &[sc::PUSH_CONSTANT, u32t]);
    let pc = m.global(p_pc, sc::PUSH_CONSTANT);
    let p_in3 = m.ty(op::TYPE_POINTER, &[sc::INPUT, v3u]);
    let p_in1 = m.ty(op::TYPE_POINTER, &[sc::INPUT, u32t]);
    let gid = m.global(p_in3, sc::INPUT);
    m.decorate(gid, &[dec::BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);
    let lid = m.global(p_in1, sc::INPUT);
    m.decorate(lid, &[dec::BUILTIN, BUILTIN_LOCAL_INVOCATION_INDEX]);
    let cu: Vec<u32> = (0..33).map(|v| m.const_u32(u32t, v)).collect();
    let c64 = m.const_u32(u32t, LOCAL_SIZE);
    let c_sem = m.const_u32(u32t, 0x108); // AcquireRelease | WorkgroupMemory
    let shared_ty = m.ty(op::TYPE_ARRAY, &[f32t, c64]);
    let p_sh = m.ty(op::TYPE_POINTER, &[sc::WORKGROUP, shared_ty]);
    let pe_sh = m.ty(op::TYPE_POINTER, &[sc::WORKGROUP, f32t]);
    let shared = m.global(p_sh, sc::WORKGROUP);
    let pf_f = m.ty(op::TYPE_POINTER, &[sc::FUNCTION, f32t]);
    let pf_u = m.ty(op::TYPE_POINTER, &[sc::FUNCTION, u32t]);
    let cf0 = m.const_u32(f32t, 0);
    let (c_ffff, c_8000, c_1f, c_3ff, c_112, c_inf) =
        (m.const_u32(u32t, 0xFFFF), m.const_u32(u32t, 0x8000), m.const_u32(u32t, 0x1F), m.const_u32(u32t, 0x3FF), m.const_u32(u32t, 112), m.const_u32(u32t, 0x7F80_0000));
    let c_2m24 = m.const_u32(f32t, 0x3380_0000);

    let func = m.id();
    m.entry_point_compute(func, "main", &[gid, lid], [LOCAL_SIZE, 1, 1]);
    m.stmt(op::FUNCTION, &[void, func, 0, fn_ty]);
    let (l_entry, l_work, l_head, l_check, l_body, l_cont, l_merge, l_after, l_sum, l_end) =
        (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    m.label(l_entry);
    let acc = m.op(op::VARIABLE, pf_f, &[sc::FUNCTION]);
    let svar = m.op(op::VARIABLE, pf_u, &[sc::FUNCTION]);
    let g = m.op(op::LOAD, v3u, &[gid]);
    let gx = m.op(op::COMPOSITE_EXTRACT, u32t, &[g, 0]);
    let r = m.op(op::SHIFT_RIGHT_LOGICAL, u32t, &[gx, cu[5]]);
    let lane = m.op(op::BITWISE_AND, u32t, &[gx, cu[31]]);
    let half = m.op(op::SHIFT_RIGHT_LOGICAL, u32t, &[lane, cu[1]]);
    let odd = m.op(op::BITWISE_AND, u32t, &[lane, cu[1]]);
    let shift = m.op(op::I_MUL, u32t, &[odd, cu[16]]);
    let li = m.op(op::LOAD, u32t, &[lid]);
    let prow = m.op(op::ACCESS_CHAIN, pe_pcu, &[pc, cu[0]]);
    let rows = m.op(op::LOAD, u32t, &[prow]);
    let pst = m.op(op::ACCESS_CHAIN, pe_pcu, &[pc, cu[1]]);
    let steps = m.op(op::LOAD, u32t, &[pst]);
    let inrange = m.op(op::U_LESS_THAN, tbool, &[r, rows]);
    m.stmt(op::STORE, &[acc, cf0]);
    m.stmt(op::SELECTION_MERGE, &[l_after, 0]);
    m.stmt(op::BRANCH_CONDITIONAL, &[inrange, l_work, l_after]);

    m.label(l_work);
    m.stmt(op::STORE, &[svar, cu[0]]);
    let wpr = m.op(op::I_MUL, u32t, &[steps, cu[16]]);
    let row0 = m.op(op::I_MUL, u32t, &[r, wpr]);
    let wfirst = m.op(op::I_ADD, u32t, &[row0, half]);
    m.stmt(op::BRANCH, &[l_head]);
    m.label(l_head);
    m.stmt(op::LOOP_MERGE, &[l_merge, l_cont, 0]);
    m.stmt(op::BRANCH, &[l_check]);
    m.label(l_check);
    let sv = m.op(op::LOAD, u32t, &[svar]);
    let more = m.op(op::U_LESS_THAN, tbool, &[sv, steps]);
    m.stmt(op::BRANCH_CONDITIONAL, &[more, l_body, l_merge]);

    m.label(l_body);
    // weight 32·s + lane: word row0 + 16·s + lane/2, its low half for an even lane, its high half for an odd one
    let s16 = m.op(op::I_MUL, u32t, &[sv, cu[16]]);
    let wi = m.op(op::I_ADD, u32t, &[wfirst, s16]);
    let pw = m.op(op::ACCESS_CHAIN, pe_u, &[wts, cu[0], wi]);
    let word = m.op(op::LOAD, u32t, &[pw]);
    let sh = m.op(op::SHIFT_RIGHT_LOGICAL, u32t, &[word, shift]);
    let h = m.op(op::BITWISE_AND, u32t, &[sh, c_ffff]);
    // f16 to f32 exactly, as in f16_mat_vec
    let s0 = m.op(op::BITWISE_AND, u32t, &[h, c_8000]);
    let sign = m.op(op::SHIFT_LEFT_LOGICAL, u32t, &[s0, cu[16]]);
    let e0 = m.op(op::SHIFT_RIGHT_LOGICAL, u32t, &[h, cu[10]]);
    let e = m.op(op::BITWISE_AND, u32t, &[e0, c_1f]);
    let man = m.op(op::BITWISE_AND, u32t, &[h, c_3ff]);
    let m13 = m.op(op::SHIFT_LEFT_LOGICAL, u32t, &[man, cu[13]]);
    let eb = m.op(op::I_ADD, u32t, &[e, c_112]);
    let e23 = m.op(op::SHIFT_LEFT_LOGICAL, u32t, &[eb, cu[23]]);
    let n0 = m.op(op::BITWISE_OR, u32t, &[sign, e23]);
    let normal = m.op(op::BITWISE_OR, u32t, &[n0, m13]);
    let i0 = m.op(op::BITWISE_OR, u32t, &[sign, c_inf]);
    let infnan = m.op(op::BITWISE_OR, u32t, &[i0, m13]);
    let mf = m.op(op::CONVERT_U_TO_F, f32t, &[man]);
    let sub = m.op(op::F_MUL, f32t, &[mf, c_2m24]);
    let subb = m.op(op::BITCAST, u32t, &[sub]);
    let subnormal = m.op(op::BITWISE_OR, u32t, &[subb, sign]);
    let is0 = m.op(op::I_EQUAL, tbool, &[e, cu[0]]);
    let is31 = m.op(op::I_EQUAL, tbool, &[e, c_1f]);
    let a1 = m.op(op::SELECT, u32t, &[is31, infnan, normal]);
    let b1 = m.op(op::SELECT, u32t, &[is0, subnormal, a1]);
    let wv = m.op(op::BITCAST, f32t, &[b1]);
    let s32 = m.op(op::I_MUL, u32t, &[sv, cu[32]]);
    let ai = m.op(op::I_ADD, u32t, &[s32, lane]);
    let pa = m.op(op::ACCESS_CHAIN, pe_f, &[act, cu[0], ai]);
    let av = m.op(op::LOAD, f32t, &[pa]);
    let prod = m.op(op::F_MUL, f32t, &[wv, av]); // exact: two f16 factors
    let a = m.op(op::LOAD, f32t, &[acc]);
    let n = m.op(op::F_ADD, f32t, &[a, prod]);
    m.stmt(op::STORE, &[acc, n]);
    m.stmt(op::BRANCH, &[l_cont]);
    m.label(l_cont);
    let sv2 = m.op(op::LOAD, u32t, &[svar]);
    let inc = m.op(op::I_ADD, u32t, &[sv2, cu[1]]);
    m.stmt(op::STORE, &[svar, inc]);
    m.stmt(op::BRANCH, &[l_head]);
    m.label(l_merge);
    m.stmt(op::BRANCH, &[l_after]);

    // every invocation reaches the barrier; lane 0 of each row adds the 32 chains in ggml's tree
    m.label(l_after);
    let mine = m.op(op::LOAD, f32t, &[acc]);
    let ps = m.op(op::ACCESS_CHAIN, pe_sh, &[shared, li]);
    m.stmt(op::STORE, &[ps, mine]);
    m.stmt(op::CONTROL_BARRIER, &[cu[2], cu[2], c_sem]);
    let lane0 = m.op(op::I_EQUAL, tbool, &[lane, cu[0]]);
    let do_sum = m.op(op::LOGICAL_AND, tbool, &[lane0, inrange]);
    m.stmt(op::SELECTION_MERGE, &[l_end, 0]);
    m.stmt(op::BRANCH_CONDITIONAL, &[do_sum, l_sum, l_end]);
    m.label(l_sum);
    let v: Vec<u32> = (0..32usize)
        .map(|j| {
            let ij = m.op(op::I_ADD, u32t, &[li, cu[j]]);
            let pj = m.op(op::ACCESS_CHAIN, pe_sh, &[shared, ij]);
            m.op(op::LOAD, f32t, &[pj])
        })
        .collect();
    let rl: Vec<u32> = (0..8)
        .map(|l| {
            let x = m.op(op::F_ADD, f32t, &[v[l], v[16 + l]]);
            let y = m.op(op::F_ADD, f32t, &[v[8 + l], v[24 + l]]);
            m.op(op::F_ADD, f32t, &[x, y])
        })
        .collect();
    let t: Vec<u32> = (0..4).map(|l| m.op(op::F_ADD, f32t, &[rl[l], rl[l + 4]])).collect();
    let t01 = m.op(op::F_ADD, f32t, &[t[0], t[1]]);
    let t23 = m.op(op::F_ADD, f32t, &[t[2], t[3]]);
    let total = m.op(op::F_ADD, f32t, &[t01, t23]);
    let po = m.op(op::ACCESS_CHAIN, pe_f, &[outb, cu[0], r]);
    m.stmt(op::STORE, &[po, total]);
    m.stmt(op::BRANCH, &[l_end]);
    m.label(l_end);
    m.stmt(op::RETURN, &[]);
    m.stmt(op::FUNCTION_END, &[]);
    m.words()
}

/// F16 rows repacked for [`f16_mat_vec`]: two f16 to a u32 word, the first in the low half (the file's own byte order).
pub fn pack_f16(w: &[u8]) -> Vec<u32> {
    w.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

/// The F16 kernel against the CPU's definition (`f16::vec_dot_ref`, bit-identical to ggml's `ggml_vec_dot_f16`) on
/// SmolLM2-135M's shapes (the tied output head included) and a square one. The first shape's weights carry the edges:
/// subnormals, both zeros, and the largest finite f16.
pub fn verify_f16(gpu: &super::compute::Gpu) -> Result<Vec<String>, String> {
    use crate::q1_0::{f16_to_f32, f32_to_f16};
    let mut rng = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut lines = Vec::new();
    let pipe = gpu.pipeline(&f16_mat_vec(), F16_BINDINGS, 8)?;
    let pipe32 = gpu.pipeline(&f16_mat_vec32(), F16_BINDINGS, 8)?;
    let pool = crate::par::Pool::new(std::thread::available_parallelism().map_or(1, |n| n.get()));
    for &(rows, n, edges) in &[(1000usize, 512usize, true), (1536, 576, false), (576, 1536, false), (49152, 576, false), (4096, 4096, false)] {
        let w: Vec<u16> = (0..rows * n)
            .map(|_| {
                let v = next();
                if edges && v % 8 == 0 {
                    // a subnormal, ±0, or the largest finite value, either sign
                    [(v >> 8) as u16 & 0x03FF, 0, 0x7BFF][(v >> 20) as usize % 3] | if v & 0x10000 != 0 { 0x8000 } else { 0 }
                } else {
                    f32_to_f16(((v % 20001) as f32 - 10000.0) * 1e-5 * (1.0 + (v >> 40 & 7) as f32))
                }
            })
            .collect();
        let y: Vec<u16> = (0..n).map(|i| f32_to_f16(((next() % 20001) as f32 - 10000.0) * 1e-4 * (0.05 + (i * 2654435761 % 97) as f32 * 0.02))).collect();
        let wb: Vec<u8> = w.iter().flat_map(|h| h.to_le_bytes()).collect();
        let cpu: Vec<f32> = (0..rows).map(|i| crate::f16::vec_dot_ref(&wb[i * n * 2..(i + 1) * n * 2], &y)).collect();
        let yf: Vec<f32> = y.iter().map(|&h| f16_to_f32(h)).collect();
        // the CPU's own path (all threads), for the comparison the worker will make
        let mut fast = vec![0.0f32; rows];
        let t = std::time::Instant::now();
        crate::f16::mat_vec_par(&pool, &wb, rows, &y, &mut fast);
        let cpu_ms = t.elapsed().as_secs_f64() * 1e3;
        if fast.iter().zip(&cpu).any(|(f, c)| f.to_bits() != c.to_bits()) {
            return Err(format!("f16 {rows}×{n}: the CPU's fast path differs from its definition"));
        }
        let bufs = [gpu.upload(&pack_f16(&wb))?, gpu.upload(&yf)?, gpu.buffer(rows * 4)?];
        let what = if edges { " (subnormals, zeros, the largest f16)" } else { "" };
        for (kname, p, groups) in [("f16_mat_vec", &pipe, (rows as u32).div_ceil(LOCAL_SIZE)), ("f16_mat_vec32", &pipe32, (rows as u32 * 32).div_ceil(LOCAL_SIZE))] {
            gpu.write(&bufs[2], &vec![f32::NAN; rows]);
            let t = std::time::Instant::now();
            gpu.run(p, &bufs.iter().collect::<Vec<_>>(), &[rows as u32, (n / 32) as u32], groups)?;
            let dt = t.elapsed().as_secs_f64() * 1e3;
            let got = gpu.read_f32(&bufs[2], rows);
            if let Some(i) = got.iter().zip(&cpu).position(|(g, c)| g.to_bits() != c.to_bits()) {
                return Err(format!("{kname} {rows}×{n}: row {i} differs from the CPU definition (gpu {:e}, cpu {:e})", got[i], cpu[i]));
            }
            lines.push(format!("{kname} {rows}×{n}{what}: {rows} of {rows} rows bit-exact ({dt:.2} ms; the CPU's {cpu_ms:.2} ms)"));
        }
        drop(bufs);
    }
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q1_0::{mat_vec, Q8Act};

    /// `verify_f16` can tell an order apart (0.4.94): on its kind of data, a plain left-to-right fused sum differs
    /// from ggml's 32-lane order on most rows, so a kernel that added in any other order would not pass on the card.
    #[test]
    fn f16_verify_data_is_order_sensitive() {
        use crate::q1_0::{f16_to_f32, f32_to_f16};
        let (rows, n) = (256usize, 4096usize);
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let w: Vec<u8> = (0..rows * n).flat_map(|_| { let v = next(); f32_to_f16(((v % 20001) as f32 - 10000.0) * 1e-5 * (1.0 + (v >> 40 & 7) as f32)).to_le_bytes() }).collect();
        let y: Vec<u16> = (0..n).map(|i| f32_to_f16(((next() % 20001) as f32 - 10000.0) * 1e-4 * (0.05 + (i * 2654435761 % 97) as f32 * 0.02))).collect();
        let differ = (0..rows)
            .filter(|&r| {
                let x = &w[r * n * 2..(r + 1) * n * 2];
                let plain = (0..n).fold(0.0f32, |a, k| f16_to_f32(u16::from_le_bytes([x[2 * k], x[2 * k + 1]])).mul_add(f16_to_f32(y[k]), a));
                plain.to_bits() != crate::f16::vec_dot_ref(x, &y).to_bits()
            })
            .count();
        assert!(differ > rows / 2, "only {differ} of {rows} rows tell the orders apart");
    }

    /// The F16 kernels assemble (0.4.94, 0.4.96): a SPIR-V header, and the words the pipeline is made from.
    #[test]
    fn f16_kernel_assembles() {
        for w in [f16_mat_vec(), f16_mat_vec32(), q2_0_mat_vec8()] {
            assert_eq!(w[0], 0x0723_0203);
            assert!(w.len() > 500);
        }
        assert_eq!(pack_f16(&[1, 2, 3, 4, 5, 6, 7, 8]), vec![0x0403_0201, 0x0807_0605]);
    }

    /// Every device object is released on drop (0.5.0): opening the card, making buffers and the kernel's pipeline,
    /// running it and dropping all of it, thirty times, leaves the driver's own memory counters (sysfs VRAM + GTT) where
    /// they were and bankML's `allocated` at zero each time. Before, nothing was destroyed and each round leaked.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn gpu_objects_are_released_on_drop() {
        let devs = crate::gpu::selected(&crate::gpu::discover().0);
        let Some(d) = devs.first() else {
            eprintln!("gpu lifetimes: no usable GPU on this machine; skipped");
            return;
        };
        let used = || crate::sys::gpus().iter().map(|g| g.vram_used.unwrap_or(0) + g.gtt_used.unwrap_or(0)).sum::<u64>();
        let round = || {
            let gpu = crate::gpu::compute::Gpu::open(d.index).unwrap();
            let pipe = gpu.pipeline(&q1_0_mat_vec8(), Q1_0_BINDINGS, 8).unwrap();
            let bufs: Vec<_> = (0..Q1_0_BINDINGS).map(|_| gpu.buffer(16 << 20).unwrap()).collect();
            assert!(gpu.allocated() >= (16u64 << 20) * Q1_0_BINDINGS as u64);
            gpu.run(&pipe, &bufs.iter().collect::<Vec<_>>(), &[0, 128], 1).unwrap();
            let one = gpu.buffer(4096).unwrap();
            let before_free = gpu.allocated();
            gpu.free(one);
            assert!(gpu.allocated() < before_free, "free gives its bytes back");
            drop(bufs);
            assert_eq!(gpu.allocated(), 0, "every buffer's bytes are given back when it drops");
            // the pipeline and the device go here, the device last
        };
        round(); // the first round pays the driver's one-time costs
        let base = used();
        for _ in 0..30 {
            round();
        }
        let after = used();
        let grew = after.saturating_sub(base);
        eprintln!("gpu lifetimes: {} — 30 rounds of open, {}×16 MB buffers, a pipeline, a run and drop: card memory {:.1} → {:.1} MB",
                  d.name, Q1_0_BINDINGS, base as f64 / 1e6, after as f64 / 1e6);
        // each round held at least 64 MB; a leak of even one buffer per round would show 480 MB here
        assert!(grew < 16 << 20, "card memory grew by {grew} bytes over 30 rounds: something is not released");
    }

    /// The ternary kernel (0.5.0) on every usable local GPU against `q2_0::vec_dot_ref` (the shipped ggml's float
    /// order), row by row, the bits compared: random weights with every code (3 included) and activations with a
    /// far outlier, across the 8B model's shapes.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn gpu_q2_0_mat_vec_bit_exact() {
        let devs = crate::gpu::selected(&crate::gpu::discover().0);
        if devs.is_empty() {
            eprintln!("gpu oracle: no usable GPU on this machine; skipped (bankml runs on the CPU)");
            return;
        }
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for d in &devs {
            let gpu = crate::gpu::compute::Gpu::open(d.index).unwrap();
            let pipe = gpu.pipeline(&q2_0_mat_vec(), Q1_0_BINDINGS, 8).unwrap();
            for &(rows, n) in &[(64usize, 128usize), (1000, 512), (4096, 4096), (1024, 12288), (12288, 4096)] {
                let nb = n / 64;
                let w: Vec<u8> = (0..rows * nb).flat_map(|_| {
                    let mut b = vec![0u8; 18];
                    let dd = crate::q1_0::f32_to_f16(((next() % 2000) as f32 - 1000.0) * 1e-5);
                    b[..2].copy_from_slice(&dd.to_le_bytes());
                    for x in b[2..].iter_mut() {
                        *x = next() as u8;
                    }
                    b
                }).collect();
                let mut x: Vec<f32> = (0..n).map(|_| ((next() % 20001) as f32 - 10000.0) * 1e-3).collect();
                // one block with a far outlier (a large scale, its other quants near 0); an f16 scale must stay finite:
                // the exact FMA turns an infinite scale into NaN where the CPU gives inf, so a product whose
                // activation has a non-finite scale stays on the CPU
                x[3] = -6.0e4;
                let mut q8 = vec![0u8; n / 32 * 34];
                crate::q1_0::quantize_row_q8_0(&x, &mut q8);
                let a = Q8Act::from_q8_0(n, &q8);
                let cpu: Vec<f32> = (0..rows).map(|r| crate::q2_0::vec_dot_ref(n, &w[r * nb * 18..], &q8)).collect();
                let (wd, wc) = pack_q2_0(&w, rows, n);
                let (ad, aq) = pack_act(&a);
                let (bwd, bwc, bad, baq, bout) = (gpu.upload(&wd).unwrap(), gpu.upload(&wc).unwrap(), gpu.upload(&ad).unwrap(),
                                                  gpu.upload(&aq).unwrap(), gpu.buffer(rows * 4).unwrap());
                let t = std::time::Instant::now();
                gpu.run(&pipe, &[&bwd, &bwc, &bad, &baq, &bout], &[rows as u32, nb as u32], (rows as u32).div_ceil(LOCAL_SIZE)).unwrap();
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let got = gpu.read_f32(&bout, rows);
                let same = got.iter().zip(&cpu).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
                eprintln!("gpu {}: q2_0_mat_vec {rows}×{n}: {same} of {rows} rows bit-exact against q2_0::vec_dot_ref ({ms:.2} ms)", d.name);
                assert_eq!(same, rows, "{}: first difference at row {:?}", d.name,
                           got.iter().zip(&cpu).position(|(a, b)| a.to_bits() != b.to_bits()));
            }
        }
    }

    /// Both Q1_0 kernels on every usable local GPU against the CPU kernel, including −128 quants.
    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn gpu_q1_0_mat_vec_bit_exact() {
        let devs = crate::gpu::selected(&crate::gpu::discover().0);
        if devs.is_empty() {
            eprintln!("gpu oracle: no usable GPU on this machine; skipped (bankml runs on the CPU)");
            return;
        }
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for d in &devs {
            let gpu = crate::gpu::compute::Gpu::open(d.index).unwrap();
            for (kname, spv, per_row) in [("q1_0_mat_vec", q1_0_mat_vec(), 1u32), ("q1_0_mat_vec8", q1_0_mat_vec8(), 8)] {
            let pipe = gpu.pipeline(&spv, Q1_0_BINDINGS, 8).unwrap();
            for &(rows, n) in &[(64usize, 128usize), (1000, 512), (4096, 4096), (1024, 12288), (12288, 4096)] {
                let nb = n / 128;
                let w: Vec<u8> = (0..rows * nb).flat_map(|_| {
                    let mut b = vec![0u8; 18];
                    let d = crate::q1_0::f32_to_f16(((next() % 2000) as f32 - 1000.0) * 1e-5);
                    b[..2].copy_from_slice(&d.to_le_bytes());
                    for x in b[2..].iter_mut() {
                        *x = next() as u8;
                    }
                    b
                }).collect();
                let mut x: Vec<f32> = (0..n).map(|_| ((next() % 20001) as f32 - 10000.0) * 1e-3).collect();
                x[3] = -1e9; // a block whose quants saturate to −128
                let a = Q8Act::quantize(&x);
                let mut cpu = vec![0.0f32; rows];
                mat_vec(&w, rows, &a, &mut cpu);
                let (wd, wb) = pack_q1_0(&w, rows, n);
                let (ad, aq) = pack_act(&a);
                let bufs = [gpu.upload(&wd).unwrap(), gpu.upload(&wb).unwrap(), gpu.upload(&ad).unwrap(), gpu.upload(&aq).unwrap(), gpu.buffer(rows * 4).unwrap()];
                let t = std::time::Instant::now();
                gpu.run(&pipe, &bufs.iter().collect::<Vec<_>>(), &[rows as u32, nb as u32], (rows as u32 * per_row).div_ceil(LOCAL_SIZE)).unwrap();
                let dt = t.elapsed();
                let tc = std::time::Instant::now();
                mat_vec(&w, rows, &a, &mut cpu);
                let dc = tc.elapsed();
                let got = gpu.read_f32(&bufs[4], rows);
                let same = got.iter().zip(&cpu).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
                eprintln!("gpu {}: {kname} {rows}×{n}: {same} of {rows} rows bit-exact against the CPU kernel ({:.2} ms; CPU 1 thread {:.2} ms)",
                          d.name, dt.as_secs_f64() * 1e3, dc.as_secs_f64() * 1e3);
                if same != rows {
                    let i = got.iter().zip(&cpu).position(|(a, b)| a.to_bits() != b.to_bits()).unwrap();
                    eprintln!("  first difference at row {i}: gpu {:e} cpu {:e}", got[i], cpu[i]);
                }
                assert_eq!(same, rows);
                for b in bufs {
                    gpu.free(b);
                }
            }
            }
        }
    }
}

