"""Round 2 批量实验：
1. 实锤 run.py 原地修改 mod 的问题，并打印 DLight 调度后的 matmul2 源码（看清为何慢 15 倍）。
2. 补齐 torch_plain / torch_fast 基线，并对 v8_radix16_matmul 做 torch.profiler 画像。
3. 补测 4 个低成本 Fast 变体（v12 radix16 2D perm、v13 radix32、v14 unbind w、v15 slice w）。
4. 重点：在干净未修改的 mod 上，真正手工调度 matmul（SSSR 块）！对比 v0 与 v8 在 case 2/3/4 上的收益。

用法：
    python experiments/sweep_r2.py
结果自动干净写入 sweep_r2_results.txt（不含 C++ stderr Warning）。
"""
import os
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
import tvm
from tvm import tirx, s_tir

import run
from bridge import lower, schedule_graph, build, runner


OUT_PATH = os.path.join(ROOT, "sweep_r2_results.txt")
_LOG_FH = None


def log(msg=""):
    print(msg, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(msg + "\n")
        _LOG_FH.flush()


def detect_arch():
    cap = torch.cuda.get_device_capability(0)
    return f"sm_{cap[0]}{cap[1]}"


def bench_gpu(fn, sync, warmup=8, rounds=7, repeat=8):
    for _ in range(warmup):
        fn()
    sync()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    gpu_ts = []
    for _ in range(rounds):
        sync()
        e0.record()
        for _ in range(repeat):
            fn()
        e1.record()
        sync()
        gpu_ts.append(e0.elapsed_time(e1) * 1000.0 / repeat)
    p25, med, p75 = np.percentile(gpu_ts, [25, 50, 75])
    return float(med), float(p75 - p25)


def count_funcs(mod):
    total = single_blk = multi_blk = 0
    for _, func in mod.functions_items():
        if not isinstance(func, tirx.PrimFunc):
            continue
        total += 1
        sch = s_tir.Schedule(tvm.IRModule({"main": func}))
        blocks = sch.get_child_blocks(sch.get_sblock("root"))
        if len(blocks) == 1:
            single_blk += 1
        else:
            multi_blk += 1
    return total, single_blk, multi_blk


def kron2(a, b):
    m, n = a.shape
    p, q = b.shape
    return (a.unsqueeze(1).unsqueeze(3) * b.unsqueeze(0).unsqueeze(2)).reshape(m * p, n * q)


def fused_w_from_list(ws, k, chunk):
    mat = ws[k]
    for d in range(1, chunk):
        mat = kron2(ws[k + d], mat)
    return mat


def fused_w(w, k, chunk):
    mat = w[k]
    for d in range(1, chunk):
        mat = kron2(w[k + d], mat)
    return mat


# ---------------------------------------------------------------------------
# Fast 变体
# ---------------------------------------------------------------------------
class V0MatmulBase(torch.nn.Module):
    def forward(self, x, w):
        b, n = x.shape
        l = w.shape[0]
        y = x
        for k in range(l):
            step = 1 << k
            t = y.reshape(b, n // (2 * step), 2, step)
            y = torch.matmul(w[k], t).reshape(b, n)
        return y


def make_radix_matmul(r, w_mode="index"):
    class RadixMatmul(torch.nn.Module):
        def forward(self, x, w):
            b, n = x.shape
            l = w.shape[0]
            if w_mode == "unbind":
                ws = w.unbind(0)
            elif w_mode == "slice":
                ws = [w[i:i + 1].reshape(2, 2) for i in range(l)]
            else:
                ws = None
            y = x
            k = 0
            while k < l:
                chunk = min(r, l - k)
                m = 1 << chunk
                step = 1 << k
                wf = fused_w_from_list(ws, k, chunk) if ws is not None else fused_w(w, k, chunk)
                y = y.reshape(b, n // (m * step), m, step)
                y = torch.matmul(wf, y)
                k += chunk
            return y.reshape(b, n)
    return RadixMatmul


def make_radix_2d_perm(r):
    class Radix2DPerm(torch.nn.Module):
        def forward(self, x, w):
            b, n = x.shape
            l = w.shape[0]
            y = x
            k = 0
            while k < l:
                chunk = min(r, l - k)
                m = 1 << chunk
                step = 1 << k
                g = n // (m * step)
                wf = fused_w(w, k, chunk)
                if step == 1:
                    t = y.reshape(-1, m)
                    y = torch.matmul(t, wf.T).reshape(b, n)
                else:
                    t = y.reshape(b * g, m, step).permute(0, 2, 1).reshape(-1, m)
                    t = torch.matmul(t, wf.T)
                    y = t.reshape(b * g, step, m).permute(0, 2, 1).reshape(b, n)
                k += chunk
            return y
    return Radix2DPerm


FAST_EXTRA = [
    ("v8_radix16_matmul", make_radix_matmul(4, "index")),
    ("v12_radix16_2d_perm", make_radix_2d_perm(4)),
    ("v13_radix32_matmul", make_radix_matmul(5, "index")),
    ("v14_radix16_unbind_w", make_radix_matmul(4, "unbind")),
    ("v15_radix16_slice_w", make_radix_matmul(4, "slice")),
]


# ---------------------------------------------------------------------------
# GPU Matmul 调度方案（专门针对 SSSR 块！不跳过 "R"！）
# ---------------------------------------------------------------------------
def is_target_matmul(name, axes):
    return name.startswith("matmul") and axes == "SSSR"


def m_flat(tx, unroll_r=True, use_cache_write=False):
    def cb(name, sch, block, dims, axes):
        if not is_target_matmul(name, axes):
            return False
        lc = sch.cache_write(block, 0, "local") if use_cache_write else None
        loops = sch.get_loops(block)
        l_bg, l_m, l_s, l_r = loops
        fused = sch.fuse(l_bg, l_m, l_s)
        bx, tx_l = sch.split(fused, factors=[None, tx])
        sch.bind(bx, "blockIdx.x")
        sch.bind(tx_l, "threadIdx.x")
        if lc is not None:
            sch.reverse_compute_at(lc, tx_l)
        if unroll_r:
            sch.unroll(l_r)
        return True
    return cb


def m_col_per_thread(tx, unroll_m=True, unroll_r=True, use_cache_write=False):
    """一个线程负责同一个 (bg, s) 的全部 M 行，把输入列复用 M 次！"""
    def cb(name, sch, block, dims, axes):
        if not is_target_matmul(name, axes):
            return False
        lc = sch.cache_write(block, 0, "local") if use_cache_write else None
        loops = sch.get_loops(block)
        l_bg, l_m, l_s, l_r = loops
        sch.reorder(l_bg, l_s, l_m, l_r)
        bs = sch.fuse(l_bg, l_s)
        bx, tx_l = sch.split(bs, factors=[None, tx])
        sch.bind(bx, "blockIdx.x")
        sch.bind(tx_l, "threadIdx.x")
        if lc is not None:
            sch.reverse_compute_at(lc, tx_l)
        if unroll_m:
            sch.unroll(l_m)
        if unroll_r:
            sch.unroll(l_r)
        return True
    return cb


def m_col_decomp(tx):
    """同 col_per_thread，但用 decompose_reduction 把初始化提到 r 循环外。"""
    def cb(name, sch, block, dims, axes):
        if not is_target_matmul(name, axes):
            return False
        l_bg, l_m, l_s, l_r = sch.get_loops(block)
        sch.reorder(l_bg, l_s, l_m, l_r)
        bs = sch.fuse(l_bg, l_s)
        bx, tx_l = sch.split(bs, factors=[None, tx])
        sch.bind(bx, "blockIdx.x")
        sch.bind(tx_l, "threadIdx.x")
        sch.decompose_reduction(block, l_r)
        sch.unroll(l_m)
        return True
    return cb


def m_col_cache_read_a(tx):
    """每个线程算一列 M 行，同时把该 matmul 的输入 B（列向量）或权重 A 缓存进 local。"""
    def cb(name, sch, block, dims, axes):
        if not is_target_matmul(name, axes):
            return False
        lc = sch.cache_write(block, 0, "local")
        ra = sch.cache_read(block, 1, "local")
        l_bg, l_m, l_s, l_r = sch.get_loops(block)
        sch.reorder(l_bg, l_s, l_m, l_r)
        bs = sch.fuse(l_bg, l_s)
        bx, tx_l = sch.split(bs, factors=[None, tx])
        sch.bind(bx, "blockIdx.x")
        sch.bind(tx_l, "threadIdx.x")
        sch.compute_at(ra, tx_l)
        sch.reverse_compute_at(lc, tx_l)
        sch.unroll(l_m)
        sch.unroll(l_r)
        return True
    return cb


def m_bs_grid_split(tx):
    """对 (bg, m, s) 的大块用二维 grid 切分：blockIdx.x 管 bg*s/tx，threadIdx.x 管 s。"""
    def cb(name, sch, block, dims, axes):
        if not is_target_matmul(name, axes):
            return False
        l_bg, l_m, l_s, l_r = sch.get_loops(block)
        # 确保 m 足够小时留在线程内；若 s 很小则把 bg 放进 threadIdx.x
        _, m_dim, s_dim, _ = dims
        if s_dim >= 16:
            sch.reorder(l_bg, l_s, l_m, l_r)
            s_out, s_in = sch.split(l_s, factors=[None, min(tx, s_dim)])
            sch.bind(sch.fuse(l_bg, s_out), "blockIdx.x")
            sch.bind(s_in, "threadIdx.x")
            sch.unroll(l_m)
            sch.unroll(l_r)
        else:
            sch.reorder(l_bg, l_s, l_m, l_r)
            bs = sch.fuse(l_bg, l_s)
            bx, tx_l = sch.split(bs, factors=[None, tx])
            sch.bind(bx, "blockIdx.x")
            sch.bind(tx_l, "threadIdx.x")
            sch.unroll(l_m)
            sch.unroll(l_r)
        return True
    return cb


MATMUL_SCHEDULES = [
    ("m0_dlight", lambda n, s, b, d, a: False),
    ("m1_flat_tx128", m_flat(128, unroll_r=True, use_cache_write=False)),
    ("m2_flat_tx256_cacheW", m_flat(256, unroll_r=True, use_cache_write=True)),
    ("m3_col_tx128", m_col_per_thread(128, unroll_m=True, unroll_r=True, use_cache_write=False)),
    ("m4_col_tx256", m_col_per_thread(256, unroll_m=True, unroll_r=True, use_cache_write=False)),
    ("m5_col_tx256_cacheW", m_col_per_thread(256, unroll_m=True, unroll_r=True, use_cache_write=True)),
    ("m6_col_tx256_decomp", m_col_decomp(256)),
    ("m7_col_tx256_cacheRW", m_col_cache_read_a(256)),
    ("m8_adaptive_bg_s", m_bs_grid_split(256)),
]


def profile_variant(label, cls, shape, arch):
    xs = run.inputs(shape, 2026)
    xs_gpu = tuple(x.cuda() for x in xs)
    mod = lower(cls().eval(), xs)
    exe = build(mod, arch)
    fn, sync = runner(exe, xs_gpu, gpu=True)
    try:
        from torch.profiler import profile, ProfilerActivity
        for _ in range(5):
            fn()
        sync()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                fn()
            sync()
        by_prefix = defaultdict(lambda: [0, 0.0])
        total = 0.0
        rows = []
        for evt in prof.key_averages():
            dt = getattr(evt, "device_time_total", 0.0) or getattr(evt, "cuda_time_total", 0.0)
            if dt <= 0:
                continue
            avg = dt / 5.0
            total += avg
            p = evt.key.split("_kernel")[0].rstrip("0123456789")
            by_prefix[p][0] += evt.count / 5.0
            by_prefix[p][1] += avg
            rows.append((avg, evt.count / 5.0, evt.key))
        log(f"\n[Profile] {label} | {shape} | CUDA sum={total:.2f} us/run")
        for p, (cnt, tot) in sorted(by_prefix.items(), key=lambda kv: -kv[1][1]):
            log(f"  {p:24s} calls={cnt:4.1f} total={tot:7.2f} us ({100*tot/max(total,1e-9):5.1f}%) avg={tot/max(cnt,1e-9):6.2f} us")
        for tot, cnt, name in sorted(rows, reverse=True)[:6]:
            log(f"    top: {tot:7.2f} us x{cnt:3.1f} {name}")
    except Exception as e:
        log(f"profile failed: {e}")


def part0_diagnostics(arch):
    log("==================== PART 0: DIAGNOSE run.py MUTATION & matmul2 ====================")
    import task
    shape = run.SHAPES[4]
    xs = run.inputs(shape, 2026)
    mod = lower(V0MatmulBase().eval(), xs)
    log(f"BEFORE build(mod): fns(total/single/multi) = {count_funcs(mod)}")
    log("--- BEFORE build: matmul2 ---")
    for line in mod["matmul2"].script().splitlines()[:30]:
        log(line)

    _ = build(mod, arch)
    log(f"\nAFTER  build(mod): fns(total/single/multi) = {count_funcs(mod)}")
    log("--- AFTER  build: matmul2 (first 60 lines) ---")
    for line in mod["matmul2"].script().splitlines()[:60]:
        log(line)

    # 顺手记录 PyTorch eager 基线（极快，<0.3s）
    log("\n--- PyTorch Eager GPU Baseline (cases 1..4) ---")
    sync = lambda: torch.cuda.synchronize(0)
    plain = task.Plain().eval().cuda()
    v0 = V0MatmulBase().eval().cuda()
    v8 = make_radix_matmul(4, "index")().eval().cuda()
    with torch.no_grad():
        for c in [1, 2, 3, 4]:
            s = run.SHAPES[c]
            xg = tuple(t.cuda() for t in run.inputs(s, 2026))
            tp, _ = bench_gpu(lambda: plain(*xg), sync, warmup=5, rounds=5, repeat=5)
            t0, _ = bench_gpu(lambda: v0(*xg), sync, warmup=5, rounds=5, repeat=5)
            t8, _ = bench_gpu(lambda: v8(*xg), sync, warmup=5, rounds=5, repeat=5)
            log(f"case {c} {str(s):10s} | torch_plain={tp:7.2f} us | torch_v0={t0:7.2f} us ({tp/t0:5.2f}x) | torch_v8={t8:7.2f} us ({tp/t8:5.2f}x)")

    # v8_radix16_matmul 画像
    profile_variant("v8_radix16_matmul", make_radix_matmul(4, "index"), run.SHAPES[4], arch)


def part1_fast_extra(arch):
    log("\n==================== PART 1: EXTRA FAST VARIANTS (case 2,3,4) ====================")
    for c in [2, 3, 4]:
        shape = run.SHAPES[c]
        xs = run.inputs(shape, 2026)
        xs_gpu = tuple(x.cuda() for x in xs)
        ref = run.reference(xs)
        log(f"\n--- CASE {c} {shape} ---")
        log(f"{'variant':24s} | {'ok':4s} | {'max_abs':9s} | {'fns(s/m)':10s} | {'gpu_us':8s} | {'iqr':6s} | {'vs_v8':6s}")
        base_us = None
        for name, cls in FAST_EXTRA:
            t_start = time.time()
            try:
                mod = lower(cls().eval(), xs)
                tot, sb, mb = count_funcs(mod)
                fn, sync = runner(build(mod, arch), xs_gpu, gpu=True)
                err = run.errors(fn(), ref)
                if not err["ok"]:
                    log(f"{name:24s} | FAIL | {err['max_abs']:.2e}  | {tot:2d}({sb:2d}/{mb:2d})  | accuracy failed")
                    continue
                g_med, g_iqr = bench_gpu(fn, sync)
                if name == "v8_radix16_matmul":
                    base_us = g_med
                sp = base_us / g_med if base_us else float("nan")
                log(f"{name:24s} | OK   | {err['max_abs']:.2e}  | {tot:2d}({sb:2d}/{mb:2d})  | {g_med:8.2f} | {g_iqr:6.2f} | {sp:5.2f}x  ({time.time()-t_start:.1f}s)")
            except Exception as e:
                short = str(e).splitlines()[-1][:70] if str(e) else type(e).__name__
                log(f"{name:24s} | ERR  | {'-':9s} | {'-':10s} | {short}  ({time.time()-t_start:.1f}s)")


def part2_matmul_schedules(arch):
    log("\n==================== PART 2: REAL MATMUL GPU SCHEDULES ====================")
    targets = [
        ("v0_matmul_base", V0MatmulBase),
        ("v8_radix16_matmul", make_radix_matmul(4, "index")),
    ]
    total_jobs = len(targets) * 3 * len(MATMUL_SCHEDULES)
    done = 0
    for fname, cls in targets:
        for c in [2, 3, 4]:
            shape = run.SHAPES[c]
            xs = run.inputs(shape, 2026)
            xs_gpu = tuple(x.cuda() for x in xs)
            ref = run.reference(xs)
            log(f"\n--- {fname} | CASE {c} {shape} ---")
            log(f"{'schedule':24s} | {'ok':4s} | {'max_abs':9s} | {'gpu_us':8s} | {'iqr':6s} | {'vs_m0':6s} | {'prog'}")
            base_us = None
            for sname, scb in MATMUL_SCHEDULES:
                done += 1
                t_start = time.time()
                try:
                    mod = lower(cls().eval(), xs)
                    schmod = schedule_graph(mod, scb, verbose=False)
                    fn, sync = runner(build(schmod, arch), xs_gpu, gpu=True)
                    err = run.errors(fn(), ref)
                    if not err["ok"]:
                        log(f"{sname:24s} | FAIL | {err['max_abs']:.2e}  | accuracy failed [{done}/{total_jobs}]")
                        continue
                    g_med, g_iqr = bench_gpu(fn, sync)
                    if sname == "m0_dlight":
                        base_us = g_med
                    sp = base_us / g_med if base_us else float("nan")
                    log(f"{sname:24s} | OK   | {err['max_abs']:.2e}  | {g_med:8.2f} | {g_iqr:6.2f} | {sp:5.2f}x | [{done}/{total_jobs} {time.time()-t_start:.1f}s]")
                except Exception as e:
                    short = str(e).splitlines()[-1][:70] if str(e) else type(e).__name__
                    log(f"{sname:24s} | ERR  | {'-':9s} | {short} [{done}/{total_jobs} {time.time()-t_start:.1f}s]")


def main():
    global _LOG_FH
    assert torch.cuda.is_available(), "需要在 GPU 运行时执行"
    arch = detect_arch()
    t0 = time.time()
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        _LOG_FH = fh
        log(f"GPU: {torch.cuda.get_device_name(0)} | arch={arch} | torch={torch.__version__} | tvm={tvm.__version__}")
        part0_diagnostics(arch)
        part1_fast_extra(arch)
        part2_matmul_schedules(arch)
        log(f"\nDONE! Total elapsed: {time.time()-t0:.1f}s. Saved to {OUT_PATH}")
    _LOG_FH = None


if __name__ == "__main__":
    main()
