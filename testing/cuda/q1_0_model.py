# SPDX-License-Identifier: MIT OR Apache-2.0
"""One token of Bonsai-8B on the card: every 1-bit matrix of the model, real weights from the pinned GGUF.
bankML's Q1_0 x q8_0 matrix-vector product on a CUDA card, through libcuda.so.1 alone, in PTX written here.
The arithmetic is q1_0::vec_dot_ref's, float op for float op: per 128 columns, four q8 blocks; lane l holds the integer sum
of 4 signed elements ((q ^ m) - m on i8, -128 wraps); the first block is a multiply, the other three fma into it; the Q1_0
scale fmas into the accumulator; then hsum_float_8. The answers it is checked against are bankML's own CPU kernel's
(q1_0::mat_vec, which the release gate proves against ggml b11192), written by examples/q1dump.rs."""
import ctypes, statistics, subprocess, sys, time, os
import numpy as np

def ptx(shared):
    # one thread per (row, lane); the lane's own sequence of float ops is untouched, so the bits are. hsum_float_8 is either a
    # second kernel, or (shared) done in the same kernel over the block's shared memory after a barrier
    L = [".version 7.0", ".target sm_50", ".address_size 64", ".shared .align 4 .b8 sm[1024];",
         ".visible .entry q1_0(.param .u64 ps, .param .u64 pb, .param .u64 pq, .param .u64 pd, .param .u64 pt, .param .u32 pn)", "{",
         "  .reg .u64 %s, %b, %q, %d, %y, %off, %sp;", "  .reg .u32 %t, %g, %nt, %r, %l, %sh, %n, %i, %word, %bit, %tmp;", "  .reg .s32 %qv, %m, %sum;", "  .reg .pred %p;",
         "  .reg .f32 %d0, %d1, %sf, %a, %c, " + ", ".join(f"%c{i}" for i in range(8)) + ";",
         "  ld.param.u64 %s, [ps];", "  ld.param.u64 %b, [pb];", "  ld.param.u64 %q, [pq];", "  ld.param.u64 %d, [pd];", "  ld.param.u64 %y, [pt];", "  ld.param.u32 %n, [pn];",
         "  mov.u32 %t, %tid.x;", "  mov.u32 %g, %ctaid.x;", "  mov.u32 %nt, %ntid.x;", "  mad.lo.u32 %tmp, %g, %nt, %t;",
         "  shr.u32 %r, %tmp, 3;", "  and.b32 %l, %tmp, 7;", "  shl.b32 %sh, %l, 2;", "  cvt.u64.u32 %off, %sh;", "  add.u64 %q, %q, %off;"]
    L += ["  mul.wide.u32 %off, %r, 4;", "  add.u64 %y, %y, %off;"] if shared else ["  mul.wide.u32 %off, %tmp, 4;", "  add.u64 %y, %y, %off;"]
    L += ["  mul.lo.u32 %tmp, %r, %n;", "  mul.wide.u32 %off, %tmp, 4;", "  add.u64 %s, %s, %off;", "  mul.wide.u32 %off, %tmp, 16;", "  add.u64 %b, %b, %off;",
          "  mov.u32 %i, 0;", "  mov.f32 %c, 0f00000000;", "loop:", "  ld.global.f32 %d0, [%s];"]
    for k in range(4):
        L += [f"  ld.global.u32 %word, [%b+{4 * k}];", f"  ld.global.f32 %d1, [%d+{4 * k}];", "  shr.u32 %word, %word, %sh;", "  mov.s32 %sum, 0;"]
        for j in range(4):
            L += [f"  ld.global.s8 %qv, [%q+{32 * k + j}];", f"  shr.u32 %bit, %word, {j};", "  and.b32 %bit, %bit, 1;", "  sub.s32 %m, %bit, 1;",
                  "  xor.b32 %qv, %qv, %m;", "  sub.s32 %qv, %qv, %m;", "  cvt.s32.s8 %qv, %qv;", "  add.s32 %sum, %sum, %qv;"]
        L += ["  cvt.rn.f32.s32 %sf, %sum;", "  mul.rn.f32 %a, %d1, %sf;" if k == 0 else "  fma.rn.f32 %a, %d1, %sf, %a;"]
    L += ["  fma.rn.f32 %c, %d0, %a, %c;",
          "  add.u64 %s, %s, 4;", "  add.u64 %b, %b, 16;", "  add.u64 %q, %q, 128;", "  add.u64 %d, %d, 16;", "  add.u32 %i, %i, 1;", "  setp.lt.u32 %p, %i, %n;", "  @%p bra loop;"]
    if shared:
        L += ["  mov.u64 %sp, sm;", "  mul.wide.u32 %off, %t, 4;", "  add.u64 %sp, %sp, %off;", "  st.shared.f32 [%sp], %c;", "  bar.sync 0;",
              "  setp.ne.u32 %p, %l, 0;", "  @%p bra done;"]
        L += [f"  ld.shared.f32 %c{i}, [%sp+{4 * i}];" for i in range(8)]
        L += [f"  add.rn.f32 %c{i}, %c{i}, %c{i + 4};" for i in range(4)]
        L += ["  add.rn.f32 %c0, %c0, %c2;", "  add.rn.f32 %c1, %c1, %c3;", "  add.rn.f32 %c0, %c0, %c1;", "  st.global.f32 [%y], %c0;", "done:", "  ret;", "}"]
    else:
        L += ["  st.global.f32 [%y], %c;", "  ret;", "}"]
    L += [".visible .entry hsum(.param .u64 pt, .param .u64 py)", "{", "  .reg .u64 %t, %y, %off;", "  .reg .u32 %i, %g, %nt, %r;",
          "  .reg .f32 " + ", ".join(f"%c{i}" for i in range(8)) + ";",
          "  ld.param.u64 %t, [pt];", "  ld.param.u64 %y, [py];", "  mov.u32 %i, %tid.x;", "  mov.u32 %g, %ctaid.x;", "  mov.u32 %nt, %ntid.x;", "  mad.lo.u32 %r, %g, %nt, %i;",
          "  mul.wide.u32 %off, %r, 32;", "  add.u64 %t, %t, %off;", "  mul.wide.u32 %off, %r, 4;", "  add.u64 %y, %y, %off;"]
    L += [f"  ld.global.f32 %c{i}, [%t+{4 * i}];" for i in range(8)]
    L += [f"  add.rn.f32 %c{i}, %c{i}, %c{i + 4};" for i in range(4)]
    L += ["  add.rn.f32 %c0, %c0, %c2;", "  add.rn.f32 %c1, %c1, %c3;", "  add.rn.f32 %c0, %c0, %c1;", "  st.global.f32 [%y], %c0;", "  ret;", "}"]
    return (chr(10).join(L) + chr(10)).encode() + bytes(1)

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
def kernels(shared):
    m, f, h = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    rc = cu.cuModuleLoadData(ctypes.byref(m), ptx(shared))
    if rc: print(f"the {'shared-memory' if shared else 'two-kernel'} module did not load: CUDA error {rc}", flush=True); return None
    ok(cu.cuModuleGetFunction(ctypes.byref(f), m, b"q1_0"), "cuModuleGetFunction"); ok(cu.cuModuleGetFunction(ctypes.byref(h), m, b"hsum"), "cuModuleGetFunction")
    return f, h
def up(a):
    p = ctypes.c_uint64(); ok(cu.cuMemAlloc_v2(ctypes.byref(p), a.nbytes), "cuMemAlloc"); ok(cu.cuMemcpyHtoD_v2(p, a.ctypes.data, a.nbytes), "HtoD"); return p

import mmap, struct
model, dump, secs, work = sys.argv[1], sys.argv[2], float(sys.argv[3]), "/tmp/q1work"
long_secs = float(sys.argv[4]) if len(sys.argv) > 4 else 0
os.makedirs(work, exist_ok=True)
f = open(model, "rb"); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); pos = 0
def rd(fmt):
    global pos
    v = struct.unpack_from("<" + fmt, mm, pos); pos += struct.calcsize("<" + fmt); return v[0]
def rstr():
    global pos
    n = rd("Q"); v = mm[pos:pos + n]; pos += n; return v.decode("utf-8", "replace")
SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
def rval(t):
    if t == 8: return rstr()
    if t == 9:
        et, n = rd("I"), rd("Q"); return [rval(et) for _ in range(n)]
    return rd(SC[t])
assert mm[:4] == b"GGUF"; pos = 4; ver, nt, nkv = rd("I"), rd("Q"), rd("Q")
kv = {}
for _ in range(nkv):
    k = rstr(); kv[k] = rval(rd("I"))
tens = []
for _ in range(nt):
    nm = rstr(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]; ty, off = rd("I"), rd("Q"); tens.append((nm, dims, ty, off))
al = kv.get("general.alignment", 32); base = (pos + al - 1) // al * al
mats = [(nm, d[1], d[0], base + off) for nm, d, ty, off in tens if len(d) == 2 and d[0] % 128 == 0 and nm.startswith("blk.") and nm.endswith(".weight")]
sizes = sorted(base + t[3] for t in tens) + [len(mm)]
mats = [m for m in mats if m[1] * (m[2] // 128) * 18 <= sizes[sizes.index(m[3]) + 1] - m[3] < m[1] * (m[2] // 128) * 18 + 64]
print(f"{kv.get('general.name')}: {len(mats)} 1-bit matrices in the blocks, {sum(m[1] * m[2] for m in mats) / 1e9:.2f} billion weights", flush=True)
WT = np.dtype({"names": ["d", "b"], "formats": ["<f2", ("<u4", 4)], "itemsize": 18})
kind = lambda nm: nm.split(".")[2]
KINDS = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
order = sorted(range(len(mats)), key=lambda i: (int(mats[i][0].split(".")[1]), KINDS.index(kind(mats[i][0]))))
groups, cur = [], None
for i in order:
    key = (mats[i][0].split(".")[1], {"attn_q": "qkv", "attn_k": "qkv", "attn_v": "qkv", "ffn_gate": "gu", "ffn_up": "gu"}.get(kind(mats[i][0]), kind(mats[i][0])))
    if key != cur: groups.append([]); cur = key
    groups[-1].append(i)
# bankML's CPU kernel's answers, per matrix, on the model's own weights
ins, want, cpu_ms = {}, {}, 0.0
for i, (nm, rows, n, off) in enumerate(mats):
    np.frombuffer(mm, dtype=np.uint8, count=rows * (n // 128) * 18, offset=off).tofile(f"{work}/wreal.bin")
    line = subprocess.run([dump, str(rows), str(n), work, f"{work}/wreal.bin"], capture_output=True, text=True, check=True).stdout
    cpu_ms += float(line.split("thread, ")[1].split(" ms")[0])
    ins[n] = (np.fromfile(f"{work}/qs.bin", np.int8), np.fromfile(f"{work}/d.bin", "<f4")); want[i] = np.fromfile(f"{work}/y.bin", "<f4")
# each group is one matrix on the card: its rows are independent, so one launch computes Q, K and V (or gate and up)
G, act = [], {}
for g in groups:
    n = mats[g[0]][2]; nb = n // 128; rows = sum(mats[i][1] for i in g); pad = (rows + 255) // 256 * 256
    Sx, Bx, r = np.zeros((pad, nb), np.float32), np.zeros((pad, nb, 4), np.uint32), 0
    for i in g:
        raw = np.frombuffer(mm, dtype=WT, count=mats[i][1] * nb, offset=mats[i][3]).reshape(mats[i][1], nb)
        Sx[r:r + mats[i][1]] = raw["d"].astype(np.float32); Bx[r:r + mats[i][1]] = raw["b"]; r += mats[i][1]
    G.append({"n": n, "rows": rows, "pad": pad, "s": up(Sx), "b": up(Bx), "t": up(np.zeros(pad * 8, np.float32)), "y": up(np.zeros(pad, np.float32)),
              "out": np.zeros(rows, np.float32), "want": np.concatenate([want[i] for i in g])})
for n, (Q, D) in ins.items():
    host = np.concatenate([D.view(np.uint8), Q.view(np.uint8)])      # one buffer, one copy up: the scales, then the bytes
    p = up(host); act[n] = (host, p, ctypes.c_uint64(p.value), ctypes.c_uint64(p.value + D.nbytes))
print(f"{card}: {len(mats)} matrices as {len(G)} groups on the card; the CPU kernel takes {cpu_ms:.0f} ms for one token's worth on one thread", flush=True)
def token(f, h, shared):
    for g in G:
        host, p, pd, pq = act[g["n"]]
        ok(cu.cuMemcpyHtoD_v2(p, host.ctypes.data, host.nbytes), "HtoD")
        nn = ctypes.c_uint32(g["n"] // 128)
        dst = g["y"] if shared else g["t"]
        args = (ctypes.c_void_p * 6)(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in (g["s"], g["b"], pq, pd, dst, nn)])
        ok(cu.cuLaunchKernel(f, g["pad"] // 32, 1, 1, 256, 1, 1, 0, None, args, None), "launch")
        if not shared:
            a2 = (ctypes.c_void_p * 2)(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in (g["t"], g["y"])])
            ok(cu.cuLaunchKernel(h, g["pad"] // 256, 1, 1, 256, 1, 1, 0, None, a2, None), "launch hsum")
        ok(cu.cuMemcpyDtoH_v2(g["out"].ctypes.data, g["y"], g["rows"] * 4), "DtoH")
def exact():
    return sum(int((g["out"].view(np.uint32) == g["want"].view(np.uint32)).sum()) for g in G), sum(g["rows"] for g in G)
bad, best = 0, None
for shared in (False, True):
    k = kernels(shared)
    if not k: continue
    label = "one kernel, hsum over shared memory" if shared else "two kernels, lanes then hsum"
    for g in G: g["out"][:] = 0
    token(*k, shared); same, total = exact()
    print(f"{card}: {label}: {same} of {total} rows of the model's {len(mats)} 1-bit matrices bit-exact against bankML's CPU kernel", flush=True)
    if same != total: bad += not shared; continue
    t0, per = time.perf_counter(), []
    while time.perf_counter() - t0 < secs:
        t = time.perf_counter(); token(*k, shared); per.append((time.perf_counter() - t) * 1e3)
    same, total = exact(); bad += same != total
    per.sort()
    if same == total and (best is None or statistics.median(per) < best[2]): best = (k, shared, statistics.median(per), label)
    print(f"{card}: {label}, sustained {time.perf_counter() - t0:.0f} s, {len(per)} tokens' worth ({len(G)} groups each: one copy up, one launch{'' if shared else ' pair'}, one copy down): "
          f"min {per[0]:.2f} ms, median {statistics.median(per):.2f} ms, 90th centile {per[len(per) * 9 // 10]:.2f} ms per token = {1e3 / statistics.median(per):.1f} tokens a second from the matrices alone; "
          f"still {same} of {total} rows bit-exact", flush=True)
# the card kept as busy as it can be: every group launched back to back, nothing copied, one wait per token
if long_secs and best:
    (f, h), shared, _, label = best
    def smi():
        try: return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception as e: return f"nvidia-smi: {e}"
    calls = []
    for g in G:
        host, p, pd, pq = act[g["n"]]
        nn = ctypes.c_uint32(g["n"] // 128)
        dst = g["y"] if shared else g["t"]
        a1 = (ctypes.c_void_p * 6)(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in (g["s"], g["b"], pq, pd, dst, nn)])
        a2 = (ctypes.c_void_p * 2)(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in (g["t"], g["y"])])
        calls.append((g["pad"] // 32, a1, g["pad"] // 256, a2, nn))
    weights = sum(m[1] * m[2] for m in mats)
    print(f"{card}: maximum use for {long_secs:.0f} s ({label}; {len(G)} launches per token, no copies, one wait per token); before: {smi()}", flush=True)
    t0, toks, mark, last, per = time.perf_counter(), 0, 10.0, 0, []
    while time.perf_counter() - t0 < long_secs:
        t = time.perf_counter()
        for grid, a1, hgrid, a2, nn in calls:
            ok(cu.cuLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, None, a1, None), "launch")
            if not shared: ok(cu.cuLaunchKernel(h, hgrid, 1, 1, 256, 1, 1, 0, None, a2, None), "launch hsum")
        ok(cu.cuCtxSynchronize(), "sync"); toks += 1; per.append((time.perf_counter() - t) * 1e3)
        el = time.perf_counter() - t0
        if el >= mark:
            print(f"  {el:5.0f} s: {toks} tokens' worth, {toks - last} in the last stretch; card: {smi()}", flush=True); last = toks; mark = el + 10
    dt = time.perf_counter() - t0
    for g in G: g["out"][:] = 0
    token(f, h, shared); same, total = exact(); bad += same != total
    per.sort()
    print(f"{card}: maximum use, {dt:.0f} s: {toks} tokens' worth of {kv.get('general.name')}'s 1-bit products, {toks * weights / 1e12:.1f} trillion weights, {toks * weights / dt / 1e9:.0f} billion a second; "
          f"per token min {per[0]:.2f} ms, median {statistics.median(per):.2f} ms, 90th centile {per[len(per) * 9 // 10]:.2f} ms, max {per[-1]:.0f} ms; "
          f"afterwards {same} of {total} rows bit-exact against bankML's CPU kernel", flush=True)
sys.exit(1 if bad else 0)
