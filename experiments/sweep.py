"""批量快速验证脚本：在一次 Colab 运行中定位瓶颈并横评多种 Fast 写法与 GPU 调度。

用法（在仓库根目录执行）：
    python experiments/sweep.py | tee sweep_results.txt

不修改 run.py / bridge.py；自动读取当前 GPU 的 sm_XX 架构（支持 T4 sm_75 等）。
每个变体都有独立 try/except，单个导出或编译失败不会中断后续实验。
"""
import os
import sys
import time
import traceback
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
import tvm
from tvm import relax, tirx, s_tir

import run
from bridge import lower, schedule_graph, build, runner


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------
def detect_arch():
    cap = torch.cuda.get_device_capability(0)
    return f"sm_{cap[0]}{cap[1]}"


def bench_gpu(fn, sync, warmup=8, rounds=7, repeat=8):
    """返回 (gpu_median_us, gpu_iqr_us, wall_median_us)。"""
    for _ in range(warmup):
        fn()
    sync()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    gpu_ts, wall_ts = [], []
    for _ in range(rounds):
        sync()
        t0 = time.perf_counter_ns()
        e0.record()
        for _ in range(repeat):
            fn()
        e1.record()
        sync()
        wall_ts.append((time.perf_counter_ns() - t0) / repeat / 1000.0)
        gpu_ts.append(e0.elapsed_time(e1) * 1000.0 / repeat)
    p25, med, p75 = np.percentile(gpu_ts, [25, 50, 75])
    return float(med), float(p75 - p25), float(np.median(wall_ts))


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
    """显式克罗内克积（避免前端不支持 torch.kron）。"""
    m, n = a.shape
    p, q = b.shape
    return (a.unsqueeze(1).unsqueeze(3) * b.unsqueeze(0).unsqueeze(2)).reshape(m * p, n * q)


def fused_w(w, k, chunk):
    """合并二进制位 k..k+chunk-1 的 2x2 表，返回 (2^chunk, 2^chunk)。"""
    mat = w[k]
    for d in range(1, chunk):
        mat = kron2(w[k + d], mat)
    return mat


# ---------------------------------------------------------------------------
# Fast 变体（算法 / 计算图 / 访存布局）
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


class V1MatmulNoMidReshape(torch.nn.Module):
    def forward(self, x, w):
        b, n = x.shape
        l = w.shape[0]
        y = x
        for k in range(l):
            step = 1 << k
            y = y.reshape(b, n // (2 * step), 2, step)
            y = torch.matmul(w[k], y)
        return y.reshape(b, n)


class V2ExplicitSliceCat(torch.nn.Module):
    def forward(self, x, w):
        b, n = x.shape
        l = w.shape[0]
        y = x
        for k in range(l):
            step = 1 << k
            t = y.reshape(b, n // (2 * step), 2, step)
            t0 = t[:, :, 0:1, :]
            t1 = t[:, :, 1:2, :]
            w00 = w[k:k + 1, 0:1, 0:1].unsqueeze(-1)
            w01 = w[k:k + 1, 0:1, 1:2].unsqueeze(-1)
            w10 = w[k:k + 1, 1:2, 0:1].unsqueeze(-1)
            w11 = w[k:k + 1, 1:2, 1:2].unsqueeze(-1)
            o0 = w00 * t0 + w01 * t1
            o1 = w10 * t0 + w11 * t1
            y = torch.cat((o0, o1), dim=2).reshape(b, n)
        return y


class V3ExplicitUnbindStack(torch.nn.Module):
    def forward(self, x, w):
        b, n = x.shape
        l = w.shape[0]
        y = x
        for k in range(l):
            step = 1 << k
            t = y.reshape(b, n // (2 * step), 2, step)
            t0, t1 = t.unbind(dim=2)
            wk = w[k]
            o0 = wk[0, 0] * t0 + wk[0, 1] * t1
            o1 = wk[1, 0] * t0 + wk[1, 1] * t1
            y = torch.stack((o0, o1), dim=2).reshape(b, n)
        return y


class V4Matmul2DPerm(torch.nn.Module):
    """将当前位搬到最后一维，转成纯 2D matmul（消除 4D broadcast）。"""
    def forward(self, x, w):
        b, n = x.shape
        l = w.shape[0]
        y = x
        for k in range(l):
            step = 1 << k
            g = n // (2 * step)
            t = y.reshape(b * g, 2, step).permute(0, 2, 1).reshape(-1, 2)
            t = torch.matmul(t, w[k].T)
            y = t.reshape(b * g, step, 2).permute(0, 2, 1).reshape(b, n)
        return y


class V5Einsum(torch.nn.Module):
    def forward(self, x, w):
        b, n = x.shape
        l = w.shape[0]
        y = x
        for k in range(l):
            step = 1 << k
            t = y.reshape(b, n // (2 * step), 2, step)
            y = torch.einsum("ij,bgjs->bgis", w[k], t).reshape(b, n)
        return y


def make_radix_matmul(r):
    class RadixMatmul(torch.nn.Module):
        def forward(self, x, w):
            b, n = x.shape
            l = w.shape[0]
            y = x
            k = 0
            while k < l:
                chunk = min(r, l - k)
                m = 1 << chunk
                step = 1 << k
                wf = fused_w(w, k, chunk)
                y = y.reshape(b, n // (m * step), m, step)
                y = torch.matmul(wf, y)
                k += chunk
            return y.reshape(b, n)
    return RadixMatmul


def make_radix_2d_perm(r):
    """将连续 r 位搬到最后一维，做纯 2D (-1, 2^r) @ W.T。"""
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


class V11TwoStepCyclic(torch.nn.Module):
    """把 L 位拆成低半/高半两次 2D 变换，中间仅做 1 次转置（对照用，复杂度 O(BN sqrt(N))，仅作常数与访存对比）。"""
    def forward(self, x, w):
        b, n = x.shape
        l = w.shape[0]
        lo = l // 2
        hi = l - lo
        mlo = 1 << lo
        mhi = 1 << hi
        w_lo = fused_w(w, 0, lo)
        w_hi = fused_w(w, lo, hi)
        # 低位连续直接做 2D matmul
        y = torch.matmul(x.reshape(b * mhi, mlo), w_lo.T).reshape(b, mhi, mlo)
        # 仅 1 次转置把高位甩到最后一维，再做 2D matmul
        y = torch.matmul(y.permute(0, 2, 1).reshape(b * mlo, mhi), w_hi.T).reshape(b, mlo, mhi)
        return y.permute(0, 2, 1).reshape(b, n)


FAST_VARIANTS = [
    ("v0_matmul_base", V0MatmulBase),
    ("v1_matmul_no_mid_reshape", V1MatmulNoMidReshape),
    ("v2_explicit_slice_cat", V2ExplicitSliceCat),
    ("v3_explicit_unbind_stack", V3ExplicitUnbindStack),
    ("v4_matmul_2d_perm", V4Matmul2DPerm),
    ("v5_einsum", V5Einsum),
    ("v6_radix4_matmul", make_radix_matmul(2)),
    ("v7_radix8_matmul", make_radix_matmul(3)),
    ("v8_radix16_matmul", make_radix_matmul(4)),
    ("v9_radix4_2d_perm", make_radix_2d_perm(2)),
    ("v10_radix8_2d_perm", make_radix_2d_perm(3)),
    ("v11_two_step_cyclic_sqrtN", V11TwoStepCyclic),
]


# ---------------------------------------------------------------------------
# GPU Schedule 变体（均在干净未调度的 mod 上测试，避免 run.py 的原地修改干扰）
# ---------------------------------------------------------------------------
def prod(dims):
    p = 1
    for d in dims:
        p *= d
    return p


def make_flat_schedule(tx, vec=1, ilp=1, filter_fn=None, adaptive=False):
    def cb(name, sch, block, dims, axes):
        if "R" in axes:
            return False
        if filter_fn and not filter_fn(name):
            return False
        total = prod(dims)
        if total < 1:
            return False
        t = 32 if (adaptive and total < 1024) else tx
        loops = sch.get_loops(block)
        if not loops:
            return False
        fused = sch.fuse(*loops) if len(loops) > 1 else loops[0]
        if vec > 1 and total % vec == 0 and total >= vec:
            bx, tx_l, vx_l = sch.split(fused, factors=[None, t, vec])
            sch.bind(bx, "blockIdx.x")
            sch.bind(tx_l, "threadIdx.x")
            sch.vectorize(vx_l)
            return True
        if ilp > 1 and total % ilp == 0 and total >= ilp:
            bx, tx_l, ix_l = sch.split(fused, factors=[None, t, ilp])
            sch.bind(bx, "blockIdx.x")
            sch.bind(tx_l, "threadIdx.x")
            sch.unroll(ix_l)
            return True
        bx, tx_l = sch.split(fused, factors=[None, t])
        sch.bind(bx, "blockIdx.x")
        sch.bind(tx_l, "threadIdx.x")
        return True
    return cb


SCHEDULES = [
    ("s0_dlight", lambda n, s, b, d, a: False),
    ("s1_tx64", make_flat_schedule(64)),
    ("s2_tx128", make_flat_schedule(128)),
    ("s3_tx256", make_flat_schedule(256)),
    ("s4_tx512", make_flat_schedule(512)),
    ("s5_tx1024", make_flat_schedule(1024)),
    ("s6_tx128_vec4", make_flat_schedule(128, vec=4)),
    ("s7_tx256_vec4", make_flat_schedule(256, vec=4)),
    ("s8_tx128_ilp4", make_flat_schedule(128, ilp=4)),
    ("s9_tx256_only_reshape", make_flat_schedule(256, filter_fn=lambda n: n.startswith("reshape"))),
    ("s10_tx256_only_bcast", make_flat_schedule(256, filter_fn=lambda n: n.startswith("broadcast"))),
    ("s11_adaptive_w32_t256", make_flat_schedule(256, adaptive=True)),
]


# ---------------------------------------------------------------------------
# Part 1: 单算子耗时分析（定位 case 4 的 457 us 到底是谁吃掉的）
# ---------------------------------------------------------------------------
def profile_case(cls, shape, arch):
    print("==================== PART 1: KERNEL PROFILE {} ====================".format(shape), flush=True)
    xs = run.inputs(shape, 2026)
    xs_gpu = tuple(x.cuda() for x in xs)
    mod = lower(cls().eval(), xs)
    exe = build(mod, arch)
    fn, sync = runner(exe, xs_gpu, gpu=True)

    # 方法 A: torch.profiler (CUPTI 会捕获 TVM 启动的 CUDA Kernel)
    try:
        from torch.profiler import profile, ProfilerActivity
        for _ in range(5):
            fn()
        sync()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                fn()
            sync()
        by_prefix = defaultdict(lambda: [0, 0.0])  # [calls, total_us]
        total_cuda = 0.0
        rows = []
        for evt in prof.key_averages():
            dt = getattr(evt, "device_time_total", 0.0) or getattr(evt, "cuda_time_total", 0.0)
            if dt <= 0:
                continue
            avg_per_run = dt / 5.0
            total_cuda += avg_per_run
            name = evt.key
            prefix = name.split("_kernel")[0].rstrip("0123456789")
            by_prefix[prefix][0] += evt.count / 5.0
            by_prefix[prefix][1] += avg_per_run
            rows.append((avg_per_run, evt.count / 5.0, name))
        print(f"torch.profiler CUDA sum = {total_cuda:.2f} us/run")
        print("--- By kernel prefix ---")
        for p, (cnt, tot) in sorted(by_prefix.items(), key=lambda kv: -kv[1][1]):
            print(f"  {p:28s} | calls={cnt:5.1f} | total={tot:7.2f} us ({100*tot/max(total_cuda,1e-9):5.1f}%) | avg={tot/max(cnt,1e-9):6.2f} us")
        print("--- Top 12 individual kernels ---")
        for tot, cnt, name in sorted(rows, reverse=True)[:12]:
            print(f"  {tot:7.2f} us | x{cnt:3.1f} | {name}")
    except Exception as e:
        print(f"torch.profiler failed: {e}")

    # 方法 B: Relax VM profile（若当前 TVM 0.26 支持）
    try:
        dev = tvm.cuda(0)
        vm = relax.VirtualMachine(exe, dev, profile=True)
        args = [tvm.runtime.tensor(x.detach().cpu().contiguous().numpy(), device=dev) for x in xs]
        for _ in range(3):
            vm["main"](*args)
        dev.sync()
        report = vm.profile("main", *args)
        print("--- Relax VM profile ---")
        print(report)
    except Exception as e:
        print(f"vm.profile skipped: {e}")


# ---------------------------------------------------------------------------
# Part 2: 批量测试 Fast 变体
# ---------------------------------------------------------------------------
def sweep_fast(cases, arch):
    print("\n==================== PART 2: FAST VARIANTS SWEEP ====================")
    base_times = {}
    for c in cases:
        shape = run.SHAPES[c]
        xs = run.inputs(shape, 2026)
        xs_gpu = tuple(x.cuda() for x in xs)
        ref = run.reference(xs)
        print(f"\n--- CASE {c} {shape} (B*N={shape[0]*shape[1]}) ---")
        print(f"{'variant':28s} | {'ok':5s} | {'max_abs':9s} | {'fns(s/m)':10s} | {'gpu_us':8s} | {'iqr':6s} | {'wall_us':8s} | {'vs_v0':6s}")
        for name, cls in FAST_VARIANTS:
            try:
                mod = lower(cls().eval(), xs)
                tot, sb, mb = count_funcs(mod)
                fn, sync = runner(build(mod, arch), xs_gpu, gpu=True)
                err = run.errors(fn(), ref)
                if not err["ok"]:
                    print(f"{name:28s} | FAIL  | {err['max_abs']:.2e}  | {tot:2d}({sb:2d}/{mb:2d})  | accuracy failed")
                    continue
                g_med, g_iqr, w_med = bench_gpu(fn, sync)
                if name == "v0_matmul_base":
                    base_times[c] = g_med
                sp = base_times[c] / g_med if c in base_times else float("nan")
                print(f"{name:28s} | {'OK':5s} | {err['max_abs']:.2e}  | {tot:2d}({sb:2d}/{mb:2d})  | {g_med:8.2f} | {g_iqr:6.2f} | {w_med:8.2f} | {sp:5.2f}x", flush=True)
            except Exception as e:
                short = str(e).splitlines()[-1][:70] if str(e) else type(e).__name__
                print(f"{name:28s} | ERR   | {'-':9s} | {'-':10s} | {short}", flush=True)


# ---------------------------------------------------------------------------
# Part 3: 批量测试 GPU Schedule 变体（使用干净未改动的 mod）
# ---------------------------------------------------------------------------
def sweep_schedules(fast_targets, cases, arch):
    print("\n==================== PART 3: GPU SCHEDULE SWEEP ====================")
    for fname, cls in fast_targets:
        for c in cases:
            shape = run.SHAPES[c]
            xs = run.inputs(shape, 2026)
            xs_gpu = tuple(x.cuda() for x in xs)
            ref = run.reference(xs)
            print(f"\n--- {fname} | CASE {c} {shape} ---")
            print(f"{'schedule':24s} | {'ok':5s} | {'max_abs':9s} | {'gpu_us':8s} | {'iqr':6s} | {'vs_s0':6s}")
            base_us = None
            for sname, scb in SCHEDULES:
                try:
                    # 每次重新 lower，保证 mod 未被 DLight 原地修改
                    mod = lower(cls().eval(), xs)
                    schmod = schedule_graph(mod, scb, verbose=False)
                    fn, sync = runner(build(schmod, arch), xs_gpu, gpu=True)
                    err = run.errors(fn(), ref)
                    if not err["ok"]:
                        print(f"{sname:24s} | FAIL  | {err['max_abs']:.2e}  | accuracy failed")
                        continue
                    g_med, g_iqr, _ = bench_gpu(fn, sync)
                    if sname == "s0_dlight":
                        base_us = g_med
                    sp = base_us / g_med if base_us else float("nan")
                    print(f"{sname:24s} | {'OK':5s} | {err['max_abs']:.2e}  | {g_med:8.2f} | {g_iqr:6.2f} | {sp:5.2f}x", flush=True)
                except Exception as e:
                    short = str(e).splitlines()[-1][:70] if str(e) else type(e).__name__
                    print(f"{sname:24s} | ERR   | {'-':9s} | {short}", flush=True)


def main():
    assert torch.cuda.is_available(), "需要在 GPU 运行时执行"
    arch = detect_arch()
    print(f"GPU: {torch.cuda.get_device_name(0)} | arch={arch} | torch={torch.__version__} | tvm={tvm.__version__}")

    # 1) 定位 case 4 中 457 us 的真实来源
    profile_case(V0MatmulBase, run.SHAPES[4], arch)

    # 2) 横评 12 种 Fast 变体（重点看 case 2, 3, 4）
    sweep_fast([2, 3, 4], arch)

    # 3) 横评 12 种 GPU Schedule（在 3 种典型计算图结构上测试）
    sweep_schedules(
        [
            ("v0_matmul_base", V0MatmulBase),
            ("v2_explicit_slice_cat", V2ExplicitSliceCat),
            ("v9_radix4_2d_perm", make_radix_2d_perm(2)),
        ],
        [2, 3, 4],
        arch,
    )
    print("\nDONE!")


if __name__ == "__main__":
    main()
