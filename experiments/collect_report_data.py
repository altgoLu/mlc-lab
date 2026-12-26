"""终版实验报告数据采集脚本（一次运行收齐全部报告所需的同机同卡数据）。

用法（在 Colab 仓库根目录执行）：
    python experiments/collect_report_data.py
运行结束后下载生成的 report_data.txt 即可。

说明：
- 自动识别当前 GPU 算力（支持 A100 sm_80 / L4 sm_89 / RTX 3090 sm_86 / T4 sm_75）。
- 不修改 run.py / bridge.py / task.py。
- 所有结果干净写入 report_data.txt（不含 C++ stderr Warning）。
"""
import contextlib
import io
import json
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
import task
from bridge import lower, schedule_graph, build, runner

OUT_PATH = os.path.join(ROOT, "report_data.txt")
_LOG_FH = None


def log(msg=""):
    print(msg, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(msg + "\n")
        _LOG_FH.flush()


def detect_arch():
    cap = torch.cuda.get_device_capability(0)
    return f"sm_{cap[0]}{cap[1]}"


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


def bench_gpu(fn, sync, warmup=5, rounds=9, repeat=10):
    """对齐 run.py 协议：预热 5 次，9 轮，每轮连续 repeat 次，返回完整统计。"""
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
    return dict(
        gpu_median_us=float(med),
        gpu_iqr_us=float(p75 - p25),
        wall_median_us=float(np.median(wall_ts)),
        gpu_rounds_us=gpu_ts,
    )


def kron2(a, b):
    m, n = a.shape
    p, q = b.shape
    return (a.unsqueeze(1).unsqueeze(3) * b.unsqueeze(0).unsqueeze(2)).reshape(m * p, n * q)


def fused_w(w, k, chunk):
    mat = w[k]
    for d in range(1, chunk):
        mat = kron2(w[k + d], mat)
    return mat


class V0Radix2(torch.nn.Module):
    def forward(self, x, w):
        b, n = x.shape
        l = w.shape[0]
        y = x
        for k in range(l):
            step = 1 << k
            t = y.reshape(b, n // (2 * step), 2, step)
            y = torch.matmul(w[k], t).reshape(b, n)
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


class V4Matmul2DPerm(torch.nn.Module):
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


def fp64_fast_ref(xs):
    """O(BN log N) FP64 参考值，用于大尺寸 N (避免构造 N x N 显存爆炸)。"""
    x, w = xs[0].double().cpu(), xs[1].double().cpu()
    b, n = x.shape
    l = w.shape[0]
    y = x
    for k in range(l):
        step = 1 << k
        t = y.reshape(b, n // (2 * step), 2, step)
        y = torch.matmul(w[k], t).reshape(b, n)
    return y.numpy()


def dump_env(arch):
    log("==================== SECTION 0: ENVIRONMENT ====================")
    props = torch.cuda.get_device_properties(0)
    env = dict(
        gpu_name=props.name,
        arch=arch,
        sm_count=props.multi_processor_count,
        total_mem_gb=round(props.total_memory / (1024 ** 3), 2),
        shared_mem_per_block=getattr(props, "shared_memory_per_block", None),
        python=sys.version.split()[0],
        torch=torch.__version__,
        cuda=torch.version.cuda,
        tvm=tvm.__version__,
        numpy=np.__version__,
        cpu_threads=torch.get_num_threads(),
        allow_tf32_matmul=getattr(torch.backends.cuda.matmul, "allow_tf32", None),
        allow_tf32_cudnn=getattr(torch.backends.cudnn, "allow_tf32", None),
        seed=2026,
        warmup=5,
        rounds=9,
        repeat=10,
    )
    log(json.dumps(env, ensure_ascii=False, indent=2))


def dump_section1_main(arch):
    log("\n==================== SECTION 1: MAIN BASE & TASK RESULTS (cases 0..4) ====================")
    # 1A) 官方原版 run.experiment() 直接输出（100% 对齐评分口径，含轮换墙钟计时；也会如实体现原地修改现象）
    log("\n--- 1A: OFFICIAL run.experiment() (cases 0..4, repeat=10, exact run.py pipeline) ---")
    for c in range(5):
        shape = run.SHAPES[c]
        log(f"\n[official run.experiment] CASE {c} {shape}")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            run.experiment(task, shape, "gpu", arch, seed=2026, repeat=10)
        for line in buf.getvalue().splitlines():
            log(line)

    # 1B) 公平对照：同样调用官方 run.compare()（轮换墙钟计时 + FP64 校验），唯一区别是分别 lower() 干净 mod
    log("\n--- 1B: CLEAN-MOD FAIR COMPARISON via OFFICIAL run.compare() (cases 0..4, repeat=10) ---")
    sync = lambda: torch.cuda.synchronize(0)
    plain = task.Plain().eval().cuda()
    v0_pt = V0Radix2().eval().cuda()
    fast_pt = task.Fast().eval().cuda()

    with torch.no_grad():
        for c in range(5):
            shape = run.SHAPES[c]
            xs = run.inputs(shape, 2026)
            xs_gpu = tuple(x.cuda() for x in xs)
            ref = run.reference(xs)
            log(f"\n[clean-mod run.compare] CASE {c} {shape} (B*N={shape[0]*shape[1]})")

            # PyTorch + task.Fast TVM（严格对齐 run.py 4 版本结构，仅避免 mod 被原地污染）
            mb_fast = lower(task.Fast().eval(), xs)
            mu_fast = schedule_graph(lower(task.Fast().eval(), xs), task.schedule, verbose=False)
            jobs_fast = {
                "torch_plain": (lambda: plain(*xs_gpu), sync),
                "torch_fast": (lambda: fast_pt(*xs_gpu), sync),
                "tvm_base": runner(build(mb_fast, arch), xs_gpu, gpu=True),
                "tvm_user": runner(build(mu_fast, arch), xs_gpu, gpu=True),
            }
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run.compare(jobs_fast, ref, repeat=10)
            for line in buf.getvalue().splitlines():
                log(line)

            # 补充 v0 (Radix-2) 干净 mod 对照（同样用官方 run.compare()）
            mb_v0 = lower(V0Radix2().eval(), xs)
            mu_v0 = schedule_graph(lower(V0Radix2().eval(), xs), task.schedule, verbose=False)
            jobs_v0 = {
                "torch_plain": (lambda: plain(*xs_gpu), sync),
                "torch_v0": (lambda: v0_pt(*xs_gpu), sync),
                "tvm_base": runner(build(mb_v0, arch), xs_gpu, gpu=True),
                "tvm_user": runner(build(mu_v0, arch), xs_gpu, gpu=True),
            }
            log(f"[clean-mod v0 Radix-2] CASE {c} {shape}")
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                run.compare(jobs_v0, ref, repeat=10)
            for line in buf2.getvalue().splitlines():
                log(line)


def dump_section2_runpy_repro(arch):
    log("\n==================== SECTION 2: OFFICIAL run.py IN-PLACE MUTATION & IR DUMP ====================")
    # 1) 证明 build(mod, arch) 原地修改 mod（case 4 v0）
    xs4 = run.inputs(run.SHAPES[4], 2026)
    mod4 = lower(V0Radix2().eval(), xs4)
    log(f"v0 case 4 BEFORE build(mod): {count_funcs(mod4)}")
    log("--- v0 case 4 matmul2 BEFORE DLight ---")
    log(mod4["matmul2"].script())
    _ = build(mod4, arch)
    log(f"v0 case 4 AFTER  build(mod): {count_funcs(mod4)}")
    log("--- v0 case 4 matmul2 AFTER DLight (first 55 lines) ---")
    for line in mod4["matmul2"].script().splitlines()[:55]:
        log(line)

    # 2) task.Fast 在 case 2 与 case 3 下手工调度前后的关键 matmul IR
    for c in [2, 3]:
        xs = run.inputs(run.SHAPES[c], 2026)
        m_before = lower(task.Fast().eval(), xs)
        m_after = schedule_graph(lower(task.Fast().eval(), xs), task.schedule, verbose=False)
        log(f"\n--- task.Fast CASE {c} {run.SHAPES[c]} matmul functions ---")
        for gv, func in sorted(m_before.functions_items(), key=lambda kv: kv[0].name_hint):
            if gv.name_hint.startswith("matmul"):
                log(f"\n[{gv.name_hint}] BEFORE:")
                log(func.script())
                log(f"[{gv.name_hint}] AFTER:")
                log(m_after[gv].script())


def dump_section3_ext(arch):
    log("\n==================== SECTION 3: EXTENSION (RADIX r=1..5 + BIG-N CROSSOVER) ====================")
    # 3A) Radix r=1..5 横评（case 2, 3, 4，均在干净 mod 上测 DLight 与 task.schedule）
    for c in [2, 3, 4]:
        shape = run.SHAPES[c]
        xs = run.inputs(shape, 2026)
        xs_gpu = tuple(x.cuda() for x in xs)
        ref = run.reference(xs)
        log(f"\n--- 3A RADIX SWEEP CASE {c} {shape} ---")
        log(f"{'radix':12s} | {'fns':3s} | {'base_us':8s} | {'user_us':8s} | {'sched_sp':8s} | {'ok'}")
        for r in [1, 2, 3, 4, 5]:
            cls = make_radix_matmul(r)
            try:
                mb = lower(cls().eval(), xs)
                tot = count_funcs(mb)[0]
                mu = schedule_graph(lower(cls().eval(), xs), task.schedule, verbose=False)
                fb, tsync = runner(build(mb, arch), xs_gpu, gpu=True)
                fu, _ = runner(build(mu, arch), xs_gpu, gpu=True)
                eb, eu = run.errors(fb(), ref), run.errors(fu(), ref)
                sb = bench_gpu(fb, tsync, warmup=5, rounds=7, repeat=8)
                su = bench_gpu(fu, tsync, warmup=5, rounds=7, repeat=8)
                log(f"r={r} (M={1<<r:2d})  | {tot:3d} | {sb['gpu_median_us']:8.2f} | {su['gpu_median_us']:8.2f} | {sb['gpu_median_us']/su['gpu_median_us']:7.2f}x | {eb['ok'] and eu['ok']}")
            except Exception as e:
                log(f"r={r} ERR: {str(e).splitlines()[-1][:80]}")

    # 3B) 大尺寸 N：验证位循环移位 2D perm vs 4D matmul vs Radix-16（用 FP64 O(BN log N) 参考值）
    big_shapes = [(16, 512), (8, 2048), (4, 4096), (2, 16384)]
    big_variants = [
        ("v0_radix2", V0Radix2),
        ("v4_radix2_2dperm", V4Matmul2DPerm),
        ("v8_radix16", make_radix_matmul(4)),
        ("v9_radix4_2dperm", make_radix_2d_perm(2)),
    ]
    log("\n--- 3B BIG-N CACHE / LAYOUT CROSSOVER (DLight base vs task.schedule where applicable) ---")
    for shape in big_shapes:
        xs = run.inputs(shape, 2026)
        xs_gpu = tuple(x.cuda() for x in xs)
        ref = fp64_fast_ref(xs)
        log(f"\nShape {shape} (B*N={shape[0]*shape[1]}, L={shape[1].bit_length()-1}):")
        for name, cls in big_variants:
            try:
                mb = lower(cls().eval(), xs)
                tot = count_funcs(mb)[0]
                fb, tsync = runner(build(mb, arch), xs_gpu, gpu=True)
                eb = run.errors(fb(), ref)
                sb = bench_gpu(fb, tsync, warmup=5, rounds=7, repeat=8)
                hit = []
                def _wrap(n, s, b, d, a):
                    ok = task.schedule(n, s, b, d, a)
                    if ok:
                        hit.append(n)
                    return ok
                mu = schedule_graph(lower(cls().eval(), xs), _wrap, verbose=False)
                if hit:
                    fu, _ = runner(build(mu, arch), xs_gpu, gpu=True)
                    eu = run.errors(fu(), ref)
                    su = bench_gpu(fu, tsync, warmup=5, rounds=7, repeat=8)
                    log(f"  {name:18s} | fns={tot:2d} | base={sb['gpu_median_us']:8.2f} us | user={su['gpu_median_us']:8.2f} us | sp={sb['gpu_median_us']/su['gpu_median_us']:.2f}x | ok={eb['ok'] and eu['ok']}")
                else:
                    log(f"  {name:18s} | fns={tot:2d} | base={sb['gpu_median_us']:8.2f} us | user=   (same) | sp=1.00x | ok={eb['ok']}")
            except Exception as e:
                log(f"  {name:18s} | ERR: {str(e).splitlines()[-1][:80]}")

    # 3C) task.Fast 在 case 2, 3, 4 的 torch.profiler 算子画像
    for c in [2, 3, 4]:
        shape = run.SHAPES[c]
        xs = run.inputs(shape, 2026)
        xs_gpu = tuple(x.cuda() for x in xs)
        for tag, use_sched in [("base", False), ("user", True)]:
            try:
                from torch.profiler import profile, ProfilerActivity
                mod = lower(task.Fast().eval(), xs)
                if use_sched:
                    mod = schedule_graph(mod, task.schedule, verbose=False)
                fn, sync = runner(build(mod, arch), xs_gpu, gpu=True)
                for _ in range(5):
                    fn()
                sync()
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    for _ in range(5):
                        fn()
                    sync()
                by_prefix = defaultdict(lambda: [0, 0.0])
                total = 0.0
                for evt in prof.key_averages():
                    dt = getattr(evt, "device_time_total", 0.0) or getattr(evt, "cuda_time_total", 0.0)
                    if dt <= 0:
                        continue
                    avg = dt / 5.0
                    total += avg
                    p = evt.key.split("_kernel")[0].rstrip("0123456789")
                    by_prefix[p][0] += evt.count / 5.0
                    by_prefix[p][1] += avg
                log(f"\n[Profile] task.Fast({tag}) case {c} {shape} sum={total:.2f} us/run")
                for p, (cnt, tot) in sorted(by_prefix.items(), key=lambda kv: -kv[1][1]):
                    log(f"  {p:20s} calls={cnt:4.1f} total={tot:7.2f} us ({100*tot/max(total,1e-9):5.1f}%)")
            except Exception as e:
                log(f"[Profile] skipped ({tag}, case {c}): {e}")


def main():
    global _LOG_FH
    assert torch.cuda.is_available(), "需要在 GPU 运行时执行"
    arch = detect_arch()
    t0 = time.time()
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        _LOG_FH = fh
        dump_env(arch)
        dump_section1_main(arch)
        dump_section2_runpy_repro(arch)
        dump_section3_ext(arch)
        log(f"\nDONE! Total elapsed: {time.time()-t0:.1f}s. Saved to {OUT_PATH}")
    _LOG_FH = None


if __name__ == "__main__":
    main()
