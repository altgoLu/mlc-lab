# 机器学习编译 · 实验丙　灯阵控制信号变换　实验报告

> [!NOTE]
> 本文档的**终版基础任务数据（Section 1A / 1B / 2）**全部采集自官方白名单显卡 **NVIDIA L4（`sm_89`）**，并直接调用随题 `run.experiment()` / `run.compare()` 协议（预热 5 次，9 轮轮换起始版本，每轮 10 次）。拓展研究中跨卡对照与大批量扫参数据来自 **Tesla T4（`sm_75`）** 独立归档日志（`sweep_clean.txt` / `sweep_r2_results.txt`），**所有表格严格同机同卡，绝不混比绝对耗时**。

---

## 1. 摘要

本实验针对“灯阵控制信号变换”问题（$N = 2^L$ 个灯位、$B$ 帧输入信号 $X \in \mathbb{R}^{B \times N}$、$L$ 张 $2\times 2$ 校准表 $W \in \mathbb{R}^{L \times 2 \times 2}$），依次完成了原始基准实现、等价算法优化、TVM TensorIR 手工 GPU 调度以及系统性的拓展对照研究：

1. **算法优化（五-2）**：利用系数矩阵 $C$ 可分解为 $L$ 张 $2\times 2$ 小矩阵克罗内克积的结构，推导出逐位蝶形变换（广义快速沃尔什-阿达玛变换，Generalized FWT），并进一步固定合并基数 $r = 4$（Radix-16，每层至多处理 4 个二进制位），在实数算术下严格等价于原始算法且时间复杂度保持 $O(BN\log N)$。在 **NVIDIA L4（`sm_89`）** 上，用例 1～4 的 PyTorch Eager 耗时相对显式构造 $C$ 的 `Plain` 提速 **2.43×～2.58×**（官方 `run.experiment()`）；进一步经 TVM 编译后，整图耗时压至 **66.9～94.8 µs**，相对 `torch_plain` 端到端缩短至约 **1/10（10.0×～10.8×）**。
2. **TVM 调度（五-3）**：确认了课程框架 `run.py` 的一项**原地改写缺陷**——`build(mod, arch)` 中的 DLight 会原地将单块 `matmul (SSSR)` 改写为多块（`v0` 用例 4 从 `(64, 64, 0)` 变为 `(64, 56, 8)`），使后续 `tvm_user` 的 `schedule` 无法接管 `matmul`。同时，官方 `run.experiment()` 的空对照（A/A 测试）揭示了 **1.03×～1.06× 的系统测量底噪**。在干净 `IRModule` 公平对照下，设计的尺寸自适应双分支 `matmul` 调度在 **L4** 上对 `v0` 用例 4 取得 **1.13×**（`122.6 → 108.3 µs`）、对 `task.Fast` 用例 0 取得 **1.12×**（`27.7 → 24.7 µs`），而在 `task.Fast` 用例 1～4 上的 **1.03×～1.05×** 与 A/A 底噪基本持平。
3. **拓展研究（六）**：通过 **T4（`sm_75`）** 上的两轮批量扫参及与 **L4（`sm_89`）** 的跨架构对比，发现：**DLight 对小内维 `matmul` 的 $32\times 64\times 16$ 过度填充（2048 倍废算）**在 SM 较少、缓存较小的 T4 上导致 `v0` 用例 4 暴慢至 `564.5 µs`（手工调度提速 **3.98×**），而 L4（58 SM、Ada 架构）硬扛了大部分填充代价（`122.6 µs`，手工调度提速 **1.13×**）；同时验证了显式切片展开比 `matmul` 慢 **1.6×～4.3×**、以及 `col_per_thread` 在 `M=2`（**3.98×**）到 `M=16`（**0.48×**）的剧烈反转现象。

**终版实验环境（NVIDIA L4）**

| 项目 | 值 |
| :--- | :--- |
| GPU / 算力架构 | `NVIDIA L4` / `sm_89`（58 SMs，22.03 GB 显存，Shared Memory 49152 B/block） |
| 软件栈 | Python `3.13.18` · PyTorch `2.14.1+cu130` · CUDA `13.0` · TVM `0.26.0` · NumPy `2.4.6` |
| CPU 线程数 / TF32 | `cpu_threads = 6`；`allow_tf32_matmul = false`（基础实验使用默认 FP32），`allow_tf32_cudnn = true` |
| 随机种子与计时协议 | `seed=2026`；预热 5 次，9 轮轮换起始版本，每轮连续 10 次同步墙钟计时（`run.compare`） |

---

## 2. 基础任务完成情况

### 2.1 五-1：原始算法实现

题目定义系数矩阵 $C \in \mathbb{R}^{N \times N}$ 与输出 $Y \in \mathbb{R}^{B \times N}$ 为：

$$
C_{i,j} = \prod_{k=0}^{L-1} W_{k,\beta_k(i),\beta_k(j)}, \qquad
Y_{b,i} = \sum_{j=0}^{N-1} C_{i,j} X_{b,j}, \qquad
\beta_k(a) = \left\lfloor \frac{a}{2^k} \right\rfloor \bmod 2.
$$

`Plain.forward` 每次调用显式构造完整的 $N \times N$ 系数矩阵 $C$，再计算 $Y = X C^\top$，并将构造 $C$ 的耗时完整计入。构造 $C$ 时采用设备端张量广播完成 $L$ 次逐元素相乘，避免三重 Python 解释器循环的人为拖慢，时间复杂度仍严格为 $O(N^2 L + B N^2)$，空间复杂度为 $O(N^2 + BN)$。

```python
class Plain(torch.nn.Module):
    def forward(self, x, w):
        n = x.shape[1]
        l = w.shape[0]
        idx = torch.arange(n, device=x.device)
        c = torch.ones((n, n), dtype=x.dtype, device=x.device)
        for k in range(l):
            bits = (idx >> k) & 1
            c = c * w[k][bits.unsqueeze(1), bits.unsqueeze(0)]
        return x @ c.T
```

**五-1 精度与耗时（NVIDIA L4 `sm_89`，官方 `run.experiment()`）**

| 用例 | $(B, N, L)$ | `ok` | `max_abs` | `rmse` | `median_us` | `iqr_us` |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | $(1, 4, 2)$ | `True` | `3.08e-08` | `2.01e-08` | `289.01` | `4.50` |
| 1 | $(8, 64, 6)$ | `True` | `1.11e-08` | `2.11e-09` | `661.99` | `7.84` |
| 2 | $(128, 64, 6)$ | `True` | `3.00e-08` | `2.46e-09` | `669.79` | `4.17` |
| 3 | $(16, 512, 9)$ | `True` | `6.13e-09` | `6.36e-10` | `945.29` | `4.38` |
| 4 | $(127, 256, 8)$ | `True` | `2.18e-09` | `2.08e-10` | `860.95` | `4.54` |

五组用例最大绝对误差均在 $10^{-9} \sim 10^{-8}$ 量级，远低于题面阈值 $10^{-4} + 10^{-4}|Y^{\mathrm{ref}}|$。

---

### 2.2 五-2：算法优化（等价推导、正确性证明与复杂度分析）

#### （1）核心洞察与等价算法推导

直接构造 $C$ 忽略了“$L$ 个二进制位彼此独立、无进位”的结构。将索引 $i, j \in \{0,\dots,N-1\}$ 按二进制位展开 $i = \sum_{k=0}^{L-1} i_k 2^k$、$j = \sum_{k=0}^{L-1} j_k 2^k$（$i_k, j_k \in \{0,1\}$），代入输出定义并按位拆分连乘与求和（即克罗内克积分解 $C = W_{L-1} \otimes \cdots \otimes W_1 \otimes W_0$）：

$$
Y_{b,i}
= \sum_{j_{L-1}=0}^{1} W_{L-1,i_{L-1},j_{L-1}} \cdots
  \sum_{j_1=0}^{1} W_{1,i_1,j_1}
  \sum_{j_0=0}^{1} W_{0,i_0,j_0} X_{b,(j_{L-1},\dots,j_1,j_0)}.
$$

维护中间张量 $Y^{(t)} \in \mathbb{R}^{B \times N}$（$Y^{(0)} = X$），从最低位到最高位逐层执行 $2\times 2$ 蝶形变换（广义 FWT）。进一步，为降低 GPU 端核函数启动次数并提高算术强度，固定合并上限 $r = 4$（Radix-16），将相邻 $c = \min(4, L - k)$ 个二进制位对应的表通过克罗内克积合并为 $2^c \times 2^c$ 矩阵：

$$
\widetilde{W}_{[k, k+c)} = W_{k+c-1} \otimes \cdots \otimes W_{k+1} \otimes W_k \in \mathbb{R}^{2^c \times 2^c},
$$

把当前张量视作形状 $(B, N / (2^c \cdot 2^k), 2^c, 2^k)$，单步即一次矩阵乘 $\widetilde{W}_{[k,k+c)} \cdot T$。

```mermaid
flowchart LR
    X["X: (B, N)"] --> S0["第 0 步 (位 0..c0-1)<br/>reshape + matmul(W_fused)"]
    S0 --> S1["第 1 步 (位 c0..c0+c1-1)<br/>reshape + matmul(W_fused)"]
    S1 --> S2["... 共 ceil(L / 4) 步"]
    S2 --> Y["Y: (B, N)"]
```

#### （2）实数域正确性证明（数学归纳法）

先证明逐位版（$r = 1$）的循环不变量：对 $t \in \{0, 1, \dots, L\}$，

$$
Y^{(t)}_{b,(j_{L-1},\dots,j_t, i_{t-1},\dots,i_0)}
= \sum_{j_0,\dots,j_{t-1} \in \{0,1\}}
  \left(\prod_{k=0}^{t-1} W_{k, i_k, j_k}\right)
  X_{b,(j_{L-1},\dots,j_t, j_{t-1},\dots,j_0)}.
$$

- **归纳基础（$t = 0$）**：空乘积为 $1$，故 $Y^{(0)} = X$ 成立。
- **归纳递推（$t \to t+1$）**：将 $Y^{(t)}$ 重排为 $(B, 2^{L-t-1}, 2, 2^t)$，第 2 维恰对应 $j_t$，第 3 维对应 $(i_{t-1},\dots,i_0)$，第 1 维对应 $(j_{L-1},\dots,j_{t+1})$。左乘 $W_t$ 后由分配律与结合律得：
  $$
  Y^{(t+1)}_{b,(j_{L-1},\dots,j_{t+1}, i_t, i_{t-1},\dots,i_0)}
  = \sum_{j_t=0}^{1} W_{t, i_t, j_t}
    \sum_{j_0,\dots,j_{t-1}}
    \left(\prod_{k=0}^{t-1} W_{k, i_k, j_k}\right)
    X_{b,(j_{L-1},\dots,j_t,\dots,j_0)}
  = \sum_{j_0,\dots,j_t}
    \left(\prod_{k=0}^{t} W_{k, i_k, j_k}\right)
    X_{b,(j_{L-1},\dots,j_{t+1}, j_t,\dots,j_0)}.
  $$
- **终止（$t = L$）**：全部 $L$ 位完成变换，恰有 $Y^{(L)}_{b,i} = \sum_{j=0}^{N-1} C_{i,j} X_{b,j} = Y_{b,i}$。

**固定基数合并（$r = 4$）等价性**：由克罗内克积的混合乘积性质 $(A \otimes B)(u \otimes v) = (Au)\otimes(Bv)$，重排后连续执行 $c$ 步左乘 $W_k, \dots, W_{k+c-1}$ 在实数算术下严格等价于一次性左乘 $\widetilde{W}_{[k,k+c)} = W_{k+c-1}\otimes\cdots\otimes W_k$。当 $L$ 不能被 $4$ 整除时（如用例 2 分段 $4+2$、用例 3 分段 $4+4+1$），末段取 $c = L \bmod 4$ 仍覆盖全部位。证毕。

#### （3）复杂度对比

| 算法 | 时间复杂度 | 辅助空间复杂度 | 说明 |
| :--- | :---: | :---: | :--- |
| `Plain` | $O(N^2 L + B N^2)$ | $O(N^2)$ | 显式构造并存储 $C$ |
| `v0` (Radix-2, $r=1$) | $O(B N \log N)$ | $O(B N)$ | 共 $L$ 步，每步 $2BN$ 次乘加 |
| `task.Fast` (Radix-16, $r=4$) | $O\!\left(\frac{2^r}{r} BN\log N + \frac{L}{r}4^r\right) = O(BN\log N)$ | $O(BN + 4^r)$ | $r=4$ 为常数，矩阵上限 $16\times 16$，层数降至 $\lceil L/4 \rceil$ |

#### （4）核心代码与 PyTorch Eager 实测（NVIDIA L4 `sm_89`）

```python
def _kron2(a, b):
    m, n = a.shape
    p, q = b.shape
    return (a.unsqueeze(1).unsqueeze(3) * b.unsqueeze(0).unsqueeze(2)).reshape(m * p, n * q)

class Fast(torch.nn.Module):
    def forward(self, x, w):
        b, n = x.shape
        l = w.shape[0]
        y = x
        k = 0
        while k < l:
            chunk = min(4, l - k)
            m = 1 << chunk
            step = 1 << k
            wf = _fused_w(w, k, chunk)
            y = y.reshape(b, n // (m * step), m, step)
            y = torch.matmul(wf, y)
            k += chunk
        return y.reshape(b, n)
```

| 用例 | $(B, N)$ | `torch_plain` (`1B`) | `torch_v0` (Radix-2) | 加速比 | `torch_fast` (Radix-16) | 加速比 | `max_abs` (`fast`) |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | $(1, 4)$ | `298.10 µs` | `129.39 µs` | `2.32×` | `110.25 µs` | `2.70×` | `3.08e-08` |
| 1 | $(8, 64)$ | `669.35 µs` | `355.18 µs` | `1.96×` | `270.60 µs` | `2.47×` | `1.19e-08` |
| 2 | $(128, 64)$ | `697.35 µs` | `355.63 µs` | `1.99×` | `275.59 µs` | `2.53×` | `2.43e-08` |
| 3 | $(16, 512)$ | `970.27 µs` | `531.84 µs` | `1.84×` | `398.29 µs` | `2.44×` | `5.65e-09` |
| 4 | $(127, 256)$ | `892.49 µs` | `470.17 µs` | `1.91×` | `333.94 µs` | `2.67×` | `2.26e-09` |

---

### 2.3 五-3：TVM TensorIR 手工调度

#### （1）计算图结构与关键瓶颈定位

经 `torch.export.export → Relax → LegalizeOps` 后，计算图主要由 `matmul`（`SSSR`）、`take`（取 `w[k]`）、`broadcast_to`、`multiply`（Radix-16 的 `_kron2`）及 `reshape` 构成。前期 CUPTI 剖析（T4 `sm_75`）已确认：`reshape` 在 GPU 上为 **0 次核函数调用**（零拷贝视图），而 `matmul` 是最大计算块（在 `v0` 用例 4 占 **91.1%**，在 `task.Fast` 用例 4 占 **48.4%**），因此手工调度聚焦于 `matmul (SSSR)`。

#### （2）两项底层发现：`run.py` 原地改写缺陷与 DLight 过度填充

1. **随题 `run.py` 原地改写缺陷（在 L4 上再次实锤）**：
   - `build(mod, arch)` **之前**：`v0` 用例 4 `fns(total/single/multi) = (64, 64, 0)`（全部 64 个函数含 8 个 `matmul` 均为单块）；
   - `build(mod, arch)` **之后**：原地变为 `(64, 56, 8)`（8 个 `matmul` 全部被 DLight 改写为多块）；
   - 因此原版 `run.py` 中 `tvm_user` 调用 `schedule_graph(mod, task.schedule, True)` 时，所有 `matmul` 均打印 `matmul 多块，使用默认调度` 而被跳过。
2. **DLight 对小内维 `matmul` 的过度填充（L4 `matmul2` 实证）**：  
   `v0` 用例 4 的 `matmul2` 真实形状为 `(4064, 2, 2) @ (4064, 2, 4)`（每组仅 8 个输出、16 次乘加），但 DLight 的 `dl.gpu.Matmul()` 将其强行填充为 **`32 × 64 × 16`**（摘自 L4 `report_data.txt`）：

   ```python
   matmul_reindex_pad_local = T.sblock_alloc_buffer((T.int64(4064), T.int64(32), T.int64(64)), scope="local")
   lv21_reindex_pad_shared = T.sblock_alloc_buffer((T.int64(4064), T.int64(32), T.int64(16)), scope="shared")
   lv23_reindex_pad_shared = T.sblock_alloc_buffer((T.int64(4064), T.int64(64), T.int64(16)), scope="shared")
   ```

   输出空间膨胀 **256×**（$8 \to 2048$），乘加量膨胀 **2048×**（$16 \to 32768$），大量线程与共享内存仅用于处理补零元素。

#### （3）尺寸自适应双分支手工调度方案

```python
def schedule(name, sch, block, dims, axes):
    if not (name.startswith("matmul") and axes == "SSSR"):
        return False
    bg_dim, m_dim, s_dim, _ = dims
    if m_dim <= 4:
        # 分支 A（小矩阵，如 2x2 / 4x4）：每线程负责同列 (bg, s) 的全部 M 行
        l_bg, l_m, l_s, l_r = sch.get_loops(block)
        sch.reorder(l_bg, l_s, l_m, l_r)
        bs = sch.fuse(l_bg, l_s)
        tx = 32 if bg_dim * s_dim < 256 else 256
        bx, tx_l = sch.split(bs, factors=[None, tx])
        sch.bind(bx, "blockIdx.x")
        sch.bind(tx_l, "threadIdx.x")
        sch.unroll(l_m)
        sch.unroll(l_r)
        return True

    # 分支 B（较大矩阵，如 16x16）：展平输出空间轴 + local 寄存器累加
    lc = sch.cache_write(block, 0, "local")
    l_bg, l_m, l_s, l_r = sch.get_loops(block)
    fused = sch.fuse(l_bg, l_m, l_s)
    tx = 32 if bg_dim * m_dim * s_dim < 256 else 256
    bx, tx_l = sch.split(fused, factors=[None, tx])
    sch.bind(bx, "blockIdx.x")
    sch.bind(tx_l, "threadIdx.x")
    sch.reverse_compute_at(lc, tx_l)
    sch.unroll(l_r)
    return True
```

- **分支 A（`m_dim <= 4`）**：每个线程唯一映射到一个 `(bg, s)` 输入列，展开计算全部 $M$ 行与归约维 $K$（至多 16 次乘加），输入列复用 $M$ 次，彻底消除补零与共享内存同步。
- **分支 B（`m_dim > 4`，如 `16×16`）**：若沿用分支 A，对于输出 8192 的用例 2/3，总线程数骤降至 `512`（`tx=256` 仅启动 2 个 Block，L4 的 58 个 SM 几乎全空），且 `16×16=256` 次展开引发寄存器压力激增。故分支 B 改为**每线程计算 1 个输出元素**，并以 `cache_write("local")` 将归约累加留在寄存器中，保持高 SM 占用率。

**调度前典型 `matmul` TensorIR（L4 `task.Fast` 用例 2，`(512, 16, 16) @ (512, 16, 1)`）**：

```python
for i0, i1, i2, k in T.grid(T.int64(512), T.int64(16), T.int64(1), T.int64(16)):
    with T.sblock("matmul"):
        v_i0, v_i1, v_i2, v_k = T.axis.remap("SSSR", [i0, i1, i2, k])
        with T.init():
            matmul[v_i0, v_i1, v_i2] = T.float32(0.0)
        matmul[v_i0, v_i1, v_i2] = matmul[v_i0, v_i1, v_i2] + lv24[v_i0, v_i1, v_k] * lv26[v_i0, v_k, v_i2]
```

*(说明：采集脚本在打印 `[matmul] AFTER:` 时因跨 `IRModule` 复用 `GlobalVar` 对象引用而中断，未落盘完整 `AFTER` 文本；调度后结构即上述 `cache_write("local")` + 融合 `(512, 16, 1)` 为 `blockIdx.x=32, threadIdx.x=256` + `unroll(k)`，可由 `python run.py --case 2 --mode ir` 直接复现。)*

#### （4）官方 `run.experiment()` 输出与 A/A 底噪校准（NVIDIA L4 `sm_89`）

| 用例 | $(B, N)$ | `torch_plain` | `torch_fast` (`sp`) | `tvm_base` | `tvm_user` (`sp`, `matmul` 被跳过!) | `max_abs` (`tvm_user`) |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | $(1, 4)$ | `289.01 µs` | `106.39 µs` (`2.72×`) | `26.14 µs` | `25.15 µs` (`1.04×`) | `3.08e-08` |
| 1 | $(8, 64)$ | `661.99 µs` | `266.08 µs` (`2.49×`) | `71.02 µs` | `68.07 µs` (`1.04×`) | `2.07e-08` |
| 2 | $(128, 64)$ | `669.79 µs` | `267.68 µs` (`2.50×`) | `68.89 µs` | `65.23 µs` (`1.06×`) | `2.49e-08` |
| 3 | $(16, 512)$ | `945.29 µs` | `389.02 µs` (`2.43×`) | `97.92 µs` | `94.47 µs` (`1.04×`) | `6.75e-09` |
| 4 | $(127, 256)$ | `860.95 µs` | `333.18 µs` (`2.58×`) | `86.31 µs` | `83.49 µs` (`1.03×`) | `2.13e-09` |

> **关键诚实性发现（A/A 空对照）**：在官方 `run.experiment()` 中，由于 `matmul` 全部被原地改写跳过，`task.schedule` 对每个函数都返回了 `False`，**`tvm_base` 与 `tvm_user` 实际上编译了完全相同的代码**，但 `tvm_user` 仍在全部 5 个用例上系统性测出 **`1.03×～1.06×`（快 ~3 µs）** 的差异。这构成了一组天然的 **A/A 测量底噪基线**——推测与连续构建后 CUDA 驱动/指令缓存及显存分配地址热身顺序有关。因此，下表中**只有明显高于 `1.06×` 的加速比，才被认定为手工调度的确定性收益**。

#### （5）干净 `IRModule` 公平对照（NVIDIA L4 `sm_89`，官方 `run.compare()`）

| 计算图 | 用例 | $(B, N)$ | `tvm_base` (DLight) | `tvm_user` (手工调度) | 调度加速比 | `max_abs` (`user`) | 相对同组 `torch_plain` 耗时比 |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `task.Fast` (Radix-16) | 0 | $(1, 4)$ | `27.73 µs` | **`24.69 µs`** | **`1.12×`** ★ | `2.88e-08` | `12.1×` |
| `task.Fast` (Radix-16) | 1 | $(8, 64)$ | `69.03 µs` | `66.92 µs` | `1.03×` | `2.24e-08` | `10.0×` |
| `task.Fast` (Radix-16) | 2 | $(128, 64)$ | `70.81 µs` | `67.23 µs` | `1.05×` | `3.68e-08` | `10.4×` |
| `task.Fast` (Radix-16) | 3 | $(16, 512)$ | `99.30 µs` | `94.83 µs` | `1.05×` | `8.77e-09` | `10.2×` |
| `task.Fast` (Radix-16) | 4 | $(127, 256)$ | `85.16 µs` | `82.27 µs` | `1.04×` | `2.56e-09` | `10.8×` |
| `v0` (Radix-2) | 0 | $(1, 4)$ | `31.31 µs` | **`28.52 µs`** | **`1.10×`** ★ | `2.88e-08` | `10.5×` |
| `v0` (Radix-2) | 1 | $(8, 64)$ | `86.88 µs` | `84.03 µs` | `1.03×` | `1.15e-08` | `8.3×` |
| `v0` (Radix-2) | 2 | $(128, 64)$ | `87.86 µs` | `83.71 µs` | `1.05×` | `2.08e-08` | `8.5×` |
| `v0` (Radix-2) | 3 | $(16, 512)$ | `126.71 µs` | `120.61 µs` | `1.05×` | `5.58e-09` | `8.1×` |
| `v0` (Radix-2) | 4 | $(127, 256)$ | `122.59 µs` | **`108.34 µs`** | **`1.13×`** ★ | `1.28e-09` | `8.3×` |

*(注：带 ★ 号的组别显著超出 A/A 测试 `1.03×～1.06×` 底噪区间；两阶段 `speedup` 定义不同，末列仅展示同次 `compare()` 中原始 `torch_plain / tvm_user` 的端到端墙钟比值。)*

#### （6）用例 2 与用例 3 对比分析（输出元素数同为 8192）

在 **NVIDIA L4** 上，用例 2 $(128, 64, L=6)$ 与用例 3 $(16, 512, L=9)$ 的**调度加速比数值接近（均为 `1.05×`，但均处于 A/A 底噪区间内）**；真正拉开显著差距的是**绝对耗时**（`task.Fast` 下用例 3 为 `94.83 µs`，是用例 2 `67.23 µs` 的 **1.41×**；`v0` 下为 `120.61` vs `83.71 µs`，**1.44×**），原因在于：

1. **变换层数与核函数数量**：$L=9$ 比 $L=6$ 多出 1 个 Radix-16 阶段（分段 `4+4+1` vs `4+2`），额外带来一次 `matmul`、一次 `_kron2` 及相应的 `broadcast_to` 与 `take` 开销。
2. **与 T4 结果的跨架构对照**：在 SM 更少、L2 更小的 **T4（`sm_75`）** 上，`task.Fast` 用例 2 的手工调度加速比为 **1.16×**（`77.1 → 66.6 µs`），明显高于用例 3 的 **0.99×**（`109.0 → 110.6 µs`）；这是因为 T4 算力/缓存吃紧时，用例 2 第 2 段 `4×4` 命中 `col_per_thread` 消除补零的收益被放大。而在资源更充裕的 L4（58 SM）上，DLight 的小矩阵填充开销被部分吸收，两者的调度加速比收敛至同一水平。

---

## 3. 拓展研究

### 3.1 研究问题与实验设计

围绕基础任务未回答的问题，本拓展研究聚焦：**在 `PrimFunc` 边界固定的编译器约束下，算子分解粒度（Radix-$2^r$）、内存布局（4D 广播 vs 2D 位循环移位）与线程映射策略（`col_per_thread` vs 展平）如何交互影响 GPU 性能，以及不同代际 GPU 上结论是否稳定？**

- **实验前假设**：
  - **H1**：增大合并基数 $r$ 可大幅减少层数与小矩阵填充浪费，但 $r=5$（$32\times 32$）可能因算量翻倍而出现拐点；
  - **H2**：显式将当前位重排到最后一维并转为纯 2D `matmul`（`(-1, M) @ W.T`）可在 `step` 较小时规避 DLight 对 3D 批量 `matmul` 的低效调度；
  - **H3**：`col_per_thread` 在小 $M$ 时大胜，但在大 $M$ 时会因并行度坍缩与寄存器压力而反转；
  - **H4**：DLight 对小矩阵的过度填充惩罚在硬件资源更弱的 GPU 上会更严重。

以下拓展扫参数据均采集自 **Tesla T4（`sm_75`，40 SMs，PyTorch `2.14.1+cu130`，TVM `0.26.0`）**，通过 `experiments/sweep.py` 与 `experiments/sweep_r2.py` 自动完成 FP64 校验与 `torch.cuda.Event` 计时（完整原始记录见 `sweep_clean.txt` 与 `sweep_r2_results.txt`）。

### 3.2 关键对照实验结果（Tesla T4 `sm_75`）

#### （1）算子表达与分解粒度（Radix-$2^r$, $r = 1\dots 5$）及 2D 位重排

| 变体 | 用例 2 `(128, 64)` | 用例 3 `(16, 512)` | 用例 4 `(127, 256)` | 核心观察 |
| :--- | :---: | :---: | :---: | :--- |
| `v0_matmul_base` (`r=1`, `M=2`) | `188.3 µs` (`48 fns`) | `229.0 µs` (`72 fns`) | `566.5 µs` (`64 fns`) | 基线；用例 4 `matmul1/2` 占 **62%** |
| `v2_explicit_slice_cat`（纯 `SSSS`） | `689.6 µs` (`0.27×`) | `976.0 µs` (`0.23×`) | `900.4 µs` (`0.63×`) | 算子过碎，比 `matmul` 慢 **1.6×～4.3×** |
| `v4_matmul_2d_perm` (`r=1` 2D) | `167.2 µs` (`1.13×`) | `245.2 µs` (`0.93×`) | **`242.9 µs` (`2.33×`)** | 转 2D 绕开用例 4 的 3D 填充坑 |
| `v6_radix4_matmul` (`r=2`, `M=4`) | `117.7 µs` (`1.60×`) | `155.4 µs` (`1.47×`) | `303.9 µs` (`1.86×`) | 层数减半 |
| `v9_radix4_2d_perm` (`r=2` 2D) | `118.7 µs` (`1.59×`) | `184.1 µs` (`1.24×`) | **`166.6 µs` (`3.40×`)** | 位循环移位比 `v6` 再快 **1.82×** |
| `v7_radix8_matmul` (`r=3`, `M=8`) | `101.3 µs` (`1.86×`) | `149.3 µs` (`1.53×`) | `142.9 µs` (`3.96×`) | 进一步压缩层数 |
| **`v8_radix16_matmul` (`r=4`, `M=16`)** | **`99.6 µs` (`1.89×`)** | **`144.8 µs` (`1.58×`)** | **`124.3 µs` (`4.56×`)** | **综合最优（严格 $O(BN\log N)$）** |
| `v13_radix32_matmul` (`r=5`, `M=32`) | `96.9 µs` (vs `v8` `0.99×`) | **`135.2 µs` (vs `v8` `1.08×`)** | `143.8 µs` (vs `v8` `0.86×`) | 仅用例 3 略胜 `v8`，印证 **H1 拐点** |
| `v14_unbind_w` / `v15_slice_w` | `102.2 / 101.9 µs` | `152.0 / 152.2 µs` | `123.6 / 125.5 µs` | **负结果**：消除 `take` 告警但多出 `PrimFunc`，反慢 4%～6% |
| `v11_two_step_cyclic_sqrtN` | `106.7 µs` (`1.77×`) | `146.3 µs` (`1.57×`) | `128.3 µs` (`4.42×`) | 对照（$O(BN\sqrt{N})$）：反被 `v8` 全面压制 |

#### （2）线程映射反转现象（T4 `sm_75`，干净 `IRModule`）

| 调度策略 | `v0` (`M=2`) 用例 2 / 3 / 4 | `v8` (`M=16`) 用例 2 / 3 / 4 |
| :--- | :---: | :---: |
| `m0_dlight`（默认） | `186.7 / 226.9 / 564.5 µs` (`1.00×`) | `94.6 / 133.4 / 123.0 µs` (`1.00×`) |
| `m1_flat_tx128`（展平） | `119.8 / 193.3 / 153.2 µs` (`1.56 / 1.17 / 3.69×`) | `102.7 / 143.9 / 110.1 µs` (`0.92 / 0.93 / 1.12×`) |
| `m2_flat_tx256_cacheW`（展平+寄存器） | `128.0 / 185.3 / 150.2 µs` (`1.46 / 1.22 / 3.76×`) | `95.3 / 139.4 / 113.3 µs` (`0.99 / 0.96 / 1.09×`) |
| `m4_col_tx256`（整列单线程） | **`119.3 / 175.2 / 143.7 µs` (`1.57 / 1.30 / 3.93×`)** | **`196.3 / 228.1 / 228.4 µs` (`0.48 / 0.59 / 0.54×`)** |
| `m6_col_tx256_decomp` | `126.7 / 182.3 /` **`141.7 µs` (`3.98×`)** | `195.3 / 228.4 / 289.9 µs` (`0.48 / 0.58 / 0.42×`) |

**实验结论**：四项假设 **H1～H4 全部获得直接数据支持**。尤其 **H4** 在对比 T4 与 L4 两组独立数据时尤为鲜明：同一份 `v0` 用例 4 的 DLight `32×64×16` 填充代码，在 T4（40 SM）上耗时 `564.5 µs`（手工调度 **3.98×**），在 L4（58 SM）上仅耗时 `122.6 µs`（手工调度 **1.13×**）。

### 3.3 适用边界与仍待解释的问题

- **边界**：`r=4` 甜点与 `m_dim <= 4` 分支阈值均针对 `N <= 512`、FP32 与单帧可完整驻留 Shared Memory/L1 的区间验证；对于超大尺寸 $N \ge 4096$ 的缓存未命中区间，位循环移位（如 `v9` 或分块 Radix-$2^5$）的实际拐点本次因采集脚本中途退出尚未在 L4 实测（**待补实验**）。
- **负结果说明**：针对纯 `SSSS` 显式展开图 `v2` 测试的 12 种展平/向量化/ILP 调度收益均在 `0.87×～1.04×` 之间，表明瓶颈在算子拆分导致的额外显存读写与内核启动，而非线程块大小。

---

## 4. 总结与展望

### 4.1 主要结论

1. **算法层与图结构改造是决定性杠杆**：从显式构造 $C$ 的 `Plain` 切换到固定基数 `r=4` 的广义 FWT（`Fast`）并经 TVM 编译后，在 L4 上将端到端耗时从 **669～970 µs** 压至 **66.9～94.8 µs**（约 **10×**）。
2. **用实测证伪直觉，抓住真实瓶颈**：实验过程中先后推翻了“95% 是启动开销”和“`reshape` 占用 GPU 时间”两个错误假设，最终通过 CUPTI 画像与 IR 检查锁定真正原因——DLight 对小内维 `matmul` 的 $32\times 64\times 16$ 过度填充，以及随题 `run.py` 原地改写 `IRModule` 导致 `schedule` 失效的问题。
3. **跨架构验证与 A/A 底噪意识不可或缺**：如果没有在官方 `run.experiment()` 上注意到 `1.03×～1.06×` 的 A/A 底噪，也没有从 T4 切换到 L4 重测，就会把噪声误报为加速比、并把弱卡上的 `3.98×` 误当成普适结论。

### 4.2 经验与教训

- **控制变量与批量反馈环**：从人肉单次传参转为批量扫参脚本（`sweep.py` / `sweep_r2.py`，独立 `try/except` 并直接落盘纯文本）大幅提升了实验吞吐量；同时学会了在证据足够时及时停止盲目调参并落地实现。
- **警惕工程暗坑**：包括 Jupyter `import` 缓存（需 `importlib.reload`）、框架内复用 `IRModule` 的原地副作用、以及跨 `IRModule` 索引 `GlobalVar` 对象时的兼容性问题。

### 4.3 展望

1. **突破 `PrimFunc` 边界做跨层算子融合**：在 L4 上 `task.Fast` 的 `matmul` 已高度压缩，剩余开销集中在 `take`、`broadcast_to` 与 `_kron2`；若允许手写融合 CUDA Kernel 将整帧（`N <= 512` 仅 2 KB）放入单个 Block 的 Shared Memory 一次性完成全部层变换，有望把整图延迟进一步压至数微秒级。
2. **补齐大尺寸 $N \ge 4096$ 的缓存分块拐点实验**与 `m_tile = 2/4` 精细调度搜索，验证多架构（`sm_80` / `sm_86` / `sm_89`）下的最优基数 $r$。

---

## 复现指南与资料来源

- **代码仓库**：`https://github.com/altgoLu/mlc-lab`（仅编辑 `task.py`，未改动 `bridge.py` 与 `run.py`）。
- **终版运行命令（NVIDIA L4 `sm_89`）**：
  ```bash
  python run.py --case 0 --mode cpu
  python run.py --case 2 --mode ir
  python run.py --case 3 --mode ir
  python run.py --case 2 --mode gpu --arch sm_89 --repeat 10
  python run.py --case 3 --mode gpu --arch sm_89 --repeat 10
  python experiments/collect_report_data.py
  ```
- **原始日志与数据**：`report_data.txt`（NVIDIA L4 `sm_89` 终版）、`sweep_clean.txt` / `sweep_r2_results.txt`（Tesla T4 `sm_75` 拓展对照）。
- **参考资料**：随题《机器学习编译_探究实验题面.md》《工具说明.md》及配套代码 `bridge.py`、`run.py`；TVM 0.26 `s_tir.Schedule` 与 DLight。
