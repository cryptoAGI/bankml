# SPDX-License-Identifier: MIT OR Apache-2.0
"""Does a CUDA card, reached through libcuda.so.1 alone (no nvcc, no SDK), give exact IEEE bits for a hand-written PTX kernel?
fma.rn.f32 must be the correctly rounded fused product-sum; mul.rn + add.rn must stay two roundings."""
import ctypes, random, struct, sys, time
from fractions import Fraction

PTX = b"""
.version 7.0
.target sm_50
.address_size 64
.visible .entry probe(.param .u64 pa, .param .u64 pb, .param .u64 pc, .param .u64 pf, .param .u64 pm)
{
  .reg .u64 %ra, %rb, %rc, %rf, %rm, %off;
  .reg .u32 %t, %g, %d, %i;
  .reg .f32 %a, %b, %c, %f, %m;
  ld.param.u64 %ra, [pa];
  ld.param.u64 %rb, [pb];
  ld.param.u64 %rc, [pc];
  ld.param.u64 %rf, [pf];
  ld.param.u64 %rm, [pm];
  mov.u32 %t, %tid.x;
  mov.u32 %g, %ctaid.x;
  mov.u32 %d, %ntid.x;
  mad.lo.u32 %i, %g, %d, %t;
  mul.wide.u32 %off, %i, 4;
  add.u64 %ra, %ra, %off;
  add.u64 %rb, %rb, %off;
  add.u64 %rc, %rc, %off;
  add.u64 %rf, %rf, %off;
  add.u64 %rm, %rm, %off;
  ld.global.f32 %a, [%ra];
  ld.global.f32 %b, [%rb];
  ld.global.f32 %c, [%rc];
  fma.rn.f32 %f, %a, %b, %c;
  mul.rn.f32 %m, %a, %b;
  add.rn.f32 %m, %m, %c;
  st.global.f32 [%rf], %f;
  st.global.f32 [%rm], %m;
  ret;
}
\0"""

def bits(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def f32(u): return struct.unpack("<f", struct.pack("<I", u))[0]
def rn32(q):
    """The exact rational q rounded to the nearest f32, ties to even (finite inputs, no overflow here)."""
    if q == 0: return 0.0
    x = f32(bits(float(q)))                      # a neighbour; then settle it exactly
    u = bits(x)
    cands = {u, u + 1, u - 1 if u & 0x7fffffff else u}
    best = min(cands, key=lambda v: (abs(Fraction(f32(v)) - q), v & 1))
    return f32(best)

cu = ctypes.CDLL("libcuda.so.1")
def ok(rc, what):
    if rc: sys.exit(f"{what}: CUDA error {rc}")
ok(cu.cuInit(0), "cuInit")
dev, ctx, mod, fn = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
ok(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
name = ctypes.create_string_buffer(128); ok(cu.cuDeviceGetName(name, 128, dev), "cuDeviceGetName")
ver = ctypes.c_int(); cu.cuDriverGetVersion(ctypes.byref(ver))
ok(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev), "cuCtxCreate")
ok(cu.cuModuleLoadData(ctypes.byref(mod), PTX), "cuModuleLoadData (PTX)")
ok(cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"probe"), "cuModuleGetFunction")
N = 1 << 16
r = random.Random(11192)
def val(kind):
    if kind == 0: return f32(r.getrandbits(32) & 0xbfffffff | 0x30000000) * 1.0   # wide exponents, finite
    if kind == 1: return r.uniform(-4, 4)
    return struct.unpack("<e", struct.pack("<H", (r.getrandbits(16) & 0xbfff) | 0x2000))[0]  # an f16 value, as the kernels' activations
A = [f32(bits(val(i % 3))) for i in range(N)]
B = [f32(bits(val((i // 3) % 2))) for i in range(N)]
C = [f32(bits(val(1) * 2.0 ** r.randint(-30, 30))) for i in range(N)]
buf = lambda v: (ctypes.c_float * N)(*v)
ptrs = [ctypes.c_uint64() for _ in range(5)]
for p in ptrs: ok(cu.cuMemAlloc_v2(ctypes.byref(p), N * 4), "cuMemAlloc")
for p, v in zip(ptrs, (A, B, C)): ok(cu.cuMemcpyHtoD_v2(p, buf(v), N * 4), "cuMemcpyHtoD")
args = (ctypes.c_void_p * 5)(*[ctypes.cast(ctypes.pointer(p), ctypes.c_void_p) for p in ptrs])
t0 = time.time()
ok(cu.cuLaunchKernel(fn, N // 256, 1, 1, 256, 1, 1, 0, None, args, None), "cuLaunchKernel")
ok(cu.cuCtxSynchronize(), "cuCtxSynchronize")
ms = (time.time() - t0) * 1e3
F, M = (ctypes.c_float * N)(), (ctypes.c_float * N)()
ok(cu.cuMemcpyDtoH_v2(F, ptrs[3], N * 4), "cuMemcpyDtoH"); ok(cu.cuMemcpyDtoH_v2(M, ptrs[4], N * 4), "cuMemcpyDtoH")
fused = unfused = differ = 0
for i in range(N):
    a, b, c = Fraction(A[i]), Fraction(B[i]), Fraction(C[i])
    wf, wm = rn32(a * b + c), rn32(Fraction(rn32(a * b)) + c)
    fused += bits(F[i]) == bits(wf); unfused += bits(M[i]) == bits(wm); differ += bits(wf) != bits(wm)
print(f"{name.value.decode()} (CUDA driver API {ver.value}), PTX through libcuda.so.1, {N} cases, {ms:.1f} ms:")
print(f"  fma.rn.f32: {fused} of {N} are the correctly rounded fused result")
print(f"  mul.rn + add.rn: {unfused} of {N} are the two-rounding result (the two differ on {differ} of the cases, so the test can tell them apart)")
for p in ptrs: cu.cuMemFree_v2(p)
cu.cuModuleUnload(mod); cu.cuCtxDestroy_v2(ctx)
sys.exit(0 if fused == N and unfused == N else 1)
