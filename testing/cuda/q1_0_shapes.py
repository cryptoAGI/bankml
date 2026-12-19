# SPDX-License-Identifier: MIT OR Apache-2.0
"""bankML's Q1_0 x q8_0 matrix-vector product on a CUDA card, through libcuda.so.1 alone, in PTX written here.
The arithmetic is q1_0::vec_dot_ref's, float op for float op: per 128 columns, four q8 blocks; lane l holds the integer sum
of 4 signed elements ((q ^ m) - m on i8, -128 wraps); the first block is a multiply, the other three fma into it; the Q1_0
scale fmas into the accumulator; then hsum_float_8. The answers it is checked against are bankML's own CPU kernel's
(q1_0::mat_vec, which the release gate proves against ggml b11192), written by examples/q1dump.rs."""
import ctypes, statistics, subprocess, sys, time, os
import numpy as np

def ptx():
    L = [".version 7.0", ".target sm_50", ".address_size 64",
         ".visible .entry q1_0(.param .u64 ps, .param .u64 pb, .param .u64 pq, .param .u64 pd, .param .u64 py, .param .u32 pn)", "{",
         "  .reg .u64 %s, %b, %q, %d, %y, %off;", "  .reg .u32 %t, %g, %nt, %r, %n, %i, %word, %bit, %tmp;", "  .reg .s32 %qv, %m, %sum;", "  .reg .pred %p;",
         "  .reg .f32 %d0, %d1, %sf, " + ", ".join(f"%a{i}, %c{i}" for i in range(8)) + ";",
         "  ld.param.u64 %s, [ps];", "  ld.param.u64 %b, [pb];", "  ld.param.u64 %q, [pq];", "  ld.param.u64 %d, [pd];", "  ld.param.u64 %y, [py];", "  ld.param.u32 %n, [pn];",
         "  mov.u32 %t, %tid.x;", "  mov.u32 %g, %ctaid.x;", "  mov.u32 %nt, %ntid.x;", "  mad.lo.u32 %r, %g, %nt, %t;",
         "  mul.lo.u32 %tmp, %r, %n;", "  mul.wide.u32 %off, %tmp, 4;", "  add.u64 %s, %s, %off;", "  mul.wide.u32 %off, %tmp, 16;", "  add.u64 %b, %b, %off;",
         "  mul.wide.u32 %off, %r, 4;", "  add.u64 %y, %y, %off;", "  mov.u32 %i, 0;"]
    L += [f"  mov.f32 %c{l}, 0f00000000;" for l in range(8)]
    L += ["loop:", "  ld.global.f32 %d0, [%s];"]
    for k in range(4):
        L += [f"  ld.global.u32 %word, [%b+{4 * k}];", f"  ld.global.f32 %d1, [%d+{4 * k}];"]
        for l in range(8):
            L += ["  mov.s32 %sum, 0;"]
            for e in range(4 * l, 4 * l + 4):
                L += [f"  ld.global.s8 %qv, [%q+{32 * k + e}];", f"  shr.u32 %bit, %word, {e};", "  and.b32 %bit, %bit, 1;", "  sub.s32 %m, %bit, 1;",
                      "  xor.b32 %qv, %qv, %m;", "  sub.s32 %qv, %qv, %m;", "  cvt.s32.s8 %qv, %qv;", "  add.s32 %sum, %sum, %qv;"]
            L += ["  cvt.rn.f32.s32 %sf, %sum;", f"  mul.rn.f32 %a{l}, %d1, %sf;" if k == 0 else f"  fma.rn.f32 %a{l}, %d1, %sf, %a{l};"]
    L += [f"  fma.rn.f32 %c{l}, %d0, %a{l}, %c{l};" for l in range(8)]
    L += ["  add.u64 %s, %s, 4;", "  add.u64 %b, %b, 16;", "  add.u64 %q, %q, 128;", "  add.u64 %d, %d, 16;", "  add.u32 %i, %i, 1;", "  setp.lt.u32 %p, %i, %n;", "  @%p bra loop;"]
    L += [f"  add.rn.f32 %c{l}, %c{l}, %c{l + 4};" for l in range(4)]
    L += ["  add.rn.f32 %c0, %c0, %c2;", "  add.rn.f32 %c1, %c1, %c3;", "  add.rn.f32 %c0, %c0, %c1;", "  st.global.f32 [%y], %c0;", "  ret;", "}"]
    return ("\n".join(L) + "\n").encode() + b"\0"

cu = ctypes.CDLL("libcuda.so.1")
def ok(rc, what):
    if rc: sys.exit(f"{what}: CUDA error {rc}")
cu.cuMemAlloc_v2.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
ok(cu.cuInit(0), "cuInit")
dev, ctx, mod, fn = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
ok(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
name = ctypes.create_string_buffer(128); cu.cuDeviceGetName(name, 128, dev); card = name.value.decode()
ok(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
ok(cu.cuModuleLoadData(ctypes.byref(mod), ptx()), "cuModuleLoadData")
ok(cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"q1_0"), "cuModuleGetFunction")
def up(a):
    p = ctypes.c_uint64(); ok(cu.cuMemAlloc_v2(ctypes.byref(p), a.nbytes), "cuMemAlloc"); ok(cu.cuMemcpyHtoD_v2(p, a.ctypes.data, a.nbytes), "HtoD"); return p
dump, work, bad = sys.argv[1], "/tmp/q1work", 0
os.makedirs(work, exist_ok=True)
sustain = float(sys.argv[2]) if len(sys.argv) > 2 else 0
for rows, n in [(1000, 512), (4096, 4096), (1024, 12288), (12288, 4096), (2048, 12288), (151936, 4096)]:
    cpu = subprocess.run([dump, str(rows), str(n), work], capture_output=True, text=True, check=True).stdout.strip()
    nb, grid = n // 128, (rows + 255) // 256
    W = np.fromfile(f"{work}/w.bin", dtype=np.dtype([("d", "<f2"), ("b", "<u4", 4)]).newbyteorder("<") if False else np.dtype({"names": ["d", "b"], "formats": ["<f2", ("<u4", 4)], "itemsize": 18})).reshape(rows, nb)
    S = np.zeros((grid * 256, nb), np.float32); S[:rows] = W["d"].astype(np.float32)       # f16 -> f32 is exact
    B = np.zeros((grid * 256, nb, 4), np.uint32); B[:rows] = W["b"]
    Q, D, want = np.fromfile(f"{work}/qs.bin", np.int8), np.fromfile(f"{work}/d.bin", "<f4"), np.fromfile(f"{work}/y.bin", "<f4")
    ps, pb, pq, pd = up(S), up(B), up(Q), up(D)
    Y = np.zeros(grid * 256, np.float32); py = up(Y)
    nn = ctypes.c_uint32(nb)
    args = (ctypes.c_void_p * 6)(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in (ps, pb, pq, pd, py, nn)])
    kern, whole = [], []
    for _ in range(20):
        t0 = time.perf_counter()
        ok(cu.cuMemcpyHtoD_v2(pq, Q.ctypes.data, Q.nbytes), "HtoD"); ok(cu.cuMemcpyHtoD_v2(pd, D.ctypes.data, D.nbytes), "HtoD")
        t1 = time.perf_counter()
        ok(cu.cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, None, args, None), "launch"); ok(cu.cuCtxSynchronize(), "sync")
        t2 = time.perf_counter()
        ok(cu.cuMemcpyDtoH_v2(Y.ctypes.data, py, Y.nbytes), "DtoH")
        t3 = time.perf_counter()
        kern.append((t2 - t1) * 1e3); whole.append((t3 - t0) * 1e3)
    same = int((want.view(np.uint32) == Y[:rows].view(np.uint32)).sum())
    bad += same != rows
    print(f"{card}: q1_0_mat_vec {rows}×{n} in PTX: {same} of {rows} rows bit-exact against bankML's CPU kernel; kernel min {min(kern):.3f} ms, median {statistics.median(kern):.3f} ms; "
          f"with the activation up and the result down min {min(whole):.3f} ms, median {statistics.median(whole):.3f} ms (20 runs) | CPU: {cpu}", flush=True)
    if sustain and (rows, n) == (151936, 4096):
        t0, k = time.perf_counter(), 0
        while time.perf_counter() - t0 < sustain:
            for _ in range(50):
                ok(cu.cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, None, args, None), "launch")
            ok(cu.cuCtxSynchronize(), "sync"); k += 50
        dt = time.perf_counter() - t0
        ok(cu.cuMemcpyDtoH_v2(Y.ctypes.data, py, Y.nbytes), "DtoH")
        same = int((want.view(np.uint32) == Y[:rows].view(np.uint32)).sum())
        bad += same != rows
        print(f"{card}: sustained, {k} products of {rows}×{n} in {dt:.1f} s: {dt / k * 1e3:.3f} ms each, {k * rows * n / dt / 1e9:.1f} billion weights a second; the last one {same} of {rows} rows bit-exact", flush=True)
    for p in (ps, pb, pq, pd, py): cu.cuMemFree_v2(p)
sys.exit(1 if bad else 0)
