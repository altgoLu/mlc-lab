# 机器学习编译 · 实验丙　灯阵控制信号变换　实验报告

> [!NOTE]
> 本文档已完成全部**理论推导、数学证明、算法/调度设计、关键代码与实验分析框架**。文中标为 **`[待填入]`** 的单元格，等待最终目标显卡运行 [collect_report_data.py](experiments/collect_report_data.py) 后回填 `report_data.txt` 的同机同卡实测数据，并同步复核相关定量结论。括注的 **T4 初步数据** 仅作前期调试参考，**不与终版显卡数据混排**。

---

## 1. 摘要

本实验针对“灯阵控制信号变换”问题（$N = 2^L$ 个灯位、$B$ 帧输入信号 $X \in \mathbb{R}^{B \times N}$、$L$ 张 $2\times 2$ 校准表 $W \in \mathbb{R}^{L \times 2 \times 2}$），依次完成了原始基准实现、等价算法优化、TVM TensorIR 手工 GPU 调度以及系统性的拓展对照研究：

1. **算法优化（五-2）**：利用系数矩阵 $C$ 可分解为 $L$ 张 $2\times 2$ 小矩阵的克罗内克积这一结构，推导出逐位蝶形变换（广义快速沃尔什-阿达玛变换，Generalized FWT），并进一步固定合并基数 $r = 4$（Radix-16，每层至多处理 4 个二进制位），在数学上严格等价于原始算法且时间复杂度保持 $O(BN \log N)$。前期 T4（`sm_75`）调试显示，相对显式构造 $C$ 的 PyTorch 基准可获得 `[待填入: PyTorch 端加速比区间]` 的加速；终版数据：`[待填入]`。
2. **TVM 调度（五-3）**：将优化后的 PyTorch 程序导出为 Relax / TensorIR，定位出课程框架 `run.py` 在 `gpu` 模式下因先执行 `build(mod, arch)` 导致 DLight **原地改写** `matmul`（从单块 `SSSR` 变为多块）而使 `schedule` 无法接管的问题；在公平的干净 `IRModule` 对照下，设计了面向 `SSSR` `matmul` 的**尺寸自适应双分支调度**（小矩阵 $M \le 4$ 采用“每线程负责一列 $M$ 行”以复用输入并规避 DLight 的 $32\times 64\times 16$ 过度填充；较大矩阵 $M > 4$ 展平空间轴并引入 `local` 寄存器累加缓冲以维持 SM 占用率）。终版对比与用例 2/3 差异见 `[待填入]`。
3. **拓展研究（六）**：围绕“算子分解粒度（Radix-$2^r$, $r=1\dots 5$）、内存布局（4D 广播 vs 2D 位循环移位）、以及线程映射反转现象（$M=2$ 到 $M=16$）”开展系统对照实验，并延伸测试大尺寸 $N$（至 $N = 16384$）下的缓存与布局拐点。终版主要发现：`[待填入]`。

**实验环境（终版数据）**

| 项目 | 值 |
| :--- | :--- |
| GPU / 算力架构 | `[待填入: gpu_name / arch]`（前期调试：Tesla T4 / `sm_75`） |
| SM 数量 / 显存 | `[待填入: sm_count / total_mem_gb]` |
| 软件栈 | Python `[待填入]` · PyTorch `[待填入]` · CUDA `[待填入]` · TVM `[待填入]` · NumPy `[待填入]` |
| CPU 线程数 / TF32 | `[待填入: cpu_threads / allow_tf32_matmul]`（基础实验使用默认 FP32） |
| 随机种子与计时协议 | `seed=2026`；预热 5 次，9 轮，每轮连续 10 次，`torch.cuda.Event` 与同步墙钟双记录 |

---

## 2. 基础任务完成情况

### 2.1 五-1：原始算法实现

题目定义系数矩阵 $C \in \mathbb{R}^{N \times N}$ 与输出 $Y \in \mathbb{R}^{B \times N}$ 为：

$$
C_{i,j} = \prod_{k=0}^{L-1} W_{k,\beta_k(i),\beta_k(j)}, \qquad
Y_{b,i} = \sum_{j=0}^{N-1} C_{i,j} X_{b,j}, \qquad
\beta_k(a) = \left\lfloor \frac{a}{2^k} \right\rfloor \bmod 2.
$$

实现 `Plain.forward` 时严格遵循题意：**每次调用显式构造完整的 $N \times N$ 系数矩阵 $C$**，随后一次性计算全部 $B$ 帧输出 $Y = X C^\top$，并将构造 $C$ 的耗时完整计入。为了在 GPU 上避免三重 Python 解释器循环造成的人为拖慢，构造 $C$ 时采用张量广播在设备端完成 $L$ 次逐元素相乘，时间复杂度仍严格为 $O(N^2 L + B N^2)$，空间复杂度为 $O(N^2 + BN)$。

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

**五-1 精度与耗时（终版数据）**

| 用例 | $(B, N, L)$ | `ok` | `max_abs` | `rmse` | `median_us` | `iqr_us` |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | $(1, 4, 2)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| 1 | $(8, 64, 6)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| 2 | $(128, 64, 6)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| 3 | $(16, 512, 9)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| 4 | $(127, 256, 8)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |

---

### 2.2 五-2：算法优化（等价推导、正确性证明与复杂度分析）

#### （1）核心洞察与等价算法推导

直接构造 $C$ 的瓶颈在于没有利用“$L$ 个二进制位彼此独立、没有进位”的结构。将任意索引 $i, j \in \{0,\dots,N-1\}$ 按二进制位展开：

$$
i = \sum_{k=0}^{L-1} i_k 2^k, \qquad j = \sum_{k=0}^{L-1} j_k 2^k, \qquad i_k, j_k \in \{0, 1\}.
$$

代入输出定义并按位把连乘与求和逐层拆开（本质上即克罗内克积分解 $C = W_{L-1} \otimes \cdots \otimes W_1 \otimes W_0$）：

$$
Y_{b,i}
= \sum_{j_{L-1}=0}^{1} W_{L-1,i_{L-1},j_{L-1}} \cdots
  \sum_{j_1=0}^{1} W_{1,i_1,j_1}
  \sum_{j_0=0}^{1} W_{0,i_0,j_0} X_{b,(j_{L-1},\dots,j_1,j_0)}.
$$

因此，我们可以维护中间张量 $Y^{(t)} \in \mathbb{R}^{B \times N}$（令 $Y^{(0)} = X$），从最低位到最高位依次执行 $L$ 步变换；第 $k$ 步仅混合第 $k$ 个二进制位：

$$
Y^{(k+1)}_{b,(i_{L-1},\dots,i_{k+1}, i_k, j_{k-1},\dots,j_0)}
= \sum_{j_k=0}^{1} W_{k, i_k, j_k}\, Y^{(k)}_{b,(i_{L-1},\dots,i_{k+1}, j_k, j_{k-1},\dots,j_0)}.
$$

进一步，为减少 GPU 端内核启动次数并提高每步的算术强度，可将相邻的 $c \in \{1,\dots,r\}$ 个二进制位（本实验固定上限 $r = 4$，即 Radix-16）预先按克罗内克积合并为一张 $2^c \times 2^c$ 的小表：

$$
\widetilde{W}_{[k, k+c)} = W_{k+c-1} \otimes \cdots \otimes W_{k+1} \otimes W_k \in \mathbb{R}^{2^c \times 2^c},
$$

此时把张量视作形状 $(B, N / (2^c \cdot 2^k), 2^c, 2^k)$，单步计算恰好就是一次小规模矩阵乘 $\widetilde{W}_{[k,k+c)} \cdot T$。

```mermaid
flowchart LR
    X["X: (B, N)"] --> S0["第 0 步 (位 0..c0-1)<br/>reshape + matmul(W_fused)"]
    S0 --> S1["第 1 步 (位 c0..c0+c1-1)<br/>reshape + matmul(W_fused)"]
    S1 --> S2["... 共 ceil(L / r) 步"]
    S2 --> Y["Y: (B, N)"]
```

#### （2）实数域正确性证明（数学归纳法）

**命题**：对任意正整数 $L$、任意 $X \in \mathbb{R}^{B \times N}$ 与任意 $W \in \mathbb{R}^{L \times 2 \times 2}$，上述算法输出 $Y^{(L)}$ 恒等于原始算法输出 $Y$。

**证明**：先证明逐位版（$r = 1$）的循环不变量。对 $t \in \{0, 1, \dots, L\}$，定义：

$$
Y^{(t)}_{b,(i_{t-1},\dots,i_0;\; j_{L-1},\dots,j_t)}
= \sum_{j_0,\dots,j_{t-1} \in \{0,1\}}
  \left(\prod_{k=0}^{t-1} W_{k, i_k, j_k}\right)
  X_{b,(j_{L-1},\dots,j_t, j_{t-1},\dots,j_0)}.
$$

- **归纳基础（$t = 0$）**：空乘积为 $1$，空求和即原值，故 $Y^{(0)} = X$，不变量成立。
- **归纳递推（$t \to t+1$）**：将 $Y^{(t)}$ 按形状 $(B, 2^{L-t-1}, 2, 2^t)$ 重排后，第 2 维（长度 2）恰好对应高位未处理部分的最低位 $j_t$，第 3 维（长度 $2^t$）恰好对应已处理低位 $(i_{t-1},\dots,i_0)$，第 1 维对应剩余高位 $(j_{L-1},\dots,j_{t+1})$。左乘 $W_t$ 后：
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
  分配律与实数乘法结合律保证等式严格成立，不变量保持。
- **终止（$t = L$）**：全部 $L$ 位完成变换，恰有 $Y^{(L)}_{b,i} = \sum_{j=0}^{N-1} \left(\prod_{k=0}^{L-1} W_{k,i_k,j_k}\right) X_{b,j} = \sum_{j=0}^{N-1} C_{i,j} X_{b,j} = Y_{b,i}$。

**固定基数合并（$r = 4$）的等价性**：由克罗内克积的混合乘积性质 $(A \otimes B)(u \otimes v) = (Au) \otimes (Bv)$，在张量重排后连续执行 $c$ 步（位 $k, \dots, k+c-1$）的左乘 $W_k, \dots, W_{k+c-1}$，在实数算术下严格等价于一次性左乘 $\widetilde{W}_{[k,k+c)} = W_{k+c-1} \otimes \cdots \otimes W_k$。对于 $L$ 不是 $r$ 整数倍的情形（如用例 2 分段 $4+2$，用例 3 分段 $4+4+1$），最后一段取 $c = L \bmod r$ 即可覆盖全部位。证毕。

#### （3）时间与空间复杂度对比

| 算法 | 时间复杂度 | 辅助空间复杂度 | 当 $r=4$ 时说明 |
| :--- | :---: | :---: | :--- |
| 原始算法 `Plain` | $O(N^2 L + B N^2)$ | $O(N^2)$ | 显式构造并存储 $N \times N$ 矩阵 $C$ |
| 逐位变换（Radix-2, `v0`） | $O(B N \log N)$ | $O(B N)$ | 共 $L$ 步，每步 $2BN$ 次乘加 |
| 固定基数合并（Radix-$2^r$, $r=4$） | $O\!\left(\frac{2^r}{r} B N \log N + \frac{L}{r} 4^r\right) = O(B N \log N)$ | $O(B N + 4^r)$ | 因 $r=4$ 为常数，渐近仍为 $O(BN\log N)$；层数降至 $\lceil L/4 \rceil$ |

> **复杂度诚实性说明**：当 $r$ 随 $N$ 增长时（例如拓展实验中的“低半/高半两步法” $r = L/2$），复杂度会退化为 $O(BN\sqrt{N})$；而 `task.py` 中的 `Fast` 严格固定 $r = 4$（矩阵大小上限 $16 \times 16$），因此对任意 $N = 2^L$ 都保持 $O(BN\log N)$ 的渐近复杂度。

#### （4）实现代码与 PyTorch Eager 实测

最终 `task.py` 采用固定 $r = 4$ 的 `Fast.forward`（用显式 `_kron2` 替代 `torch.kron` 以保证 `torch.export` 与 TVM 0.26 前端稳定导出）：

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

**五-2 PyTorch Eager 对比（终版数据）**

| 用例 | $(B, N)$ | `torch_plain` | `torch_v0` (Radix-2) | 加速比 | `torch_fast` (Radix-16) | 加速比 | `max_abs` |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | $(1, 4)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| 1 | $(8, 64)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| 2 | $(128, 64)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| 3 | $(16, 512)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| 4 | $(127, 256)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |

*(前期 T4 调试参考：用例 1～4 `torch_plain` 为 636.9 / 675.0 / 892.7 / 867.1 µs；`torch_v0` 为 393.4 / 354.1 / 528.3 / 478.0 µs，1.62–1.91×；`torch_fast` 为 319.1 / 293.8 / 435.6 / 333.8 µs，2.00–2.60×。)*

---

### 2.3 五-3：TVM TensorIR 手工调度

#### （1）导出后的计算图特征与值得调度的块

`torch.export.export → Relax → LegalizeOps` 后，计算图主要由四类 `PrimFunc` 构成：`matmul`（`SSSR`，即 `(batch*groups, M, step, K)`）、`take`（取 `w[k]`）、`broadcast_to`（广播校准矩阵与输入）和 `reshape`。前期 `torch.profiler`（CUPTI）剖析表明：
- **`reshape` 在 GPU 上为 0 次核函数调用**（已被编译为零拷贝视图操作），并非耗时来源；
- **`matmul` 占主要耗时**（在 `v0` 用例 4 上高达 **91.1%**；在 `v8` 用例 4 上为 **48.4%**，其余由 `take` / `broadcast_to` / `multiply` 均分），因此是唯一最值得重点手工调度的核心计算块。

#### （2）关键发现：随题 `run.py` 的原地改写缺陷与 DLight 过度填充

在排查“为何手工调度在原版 `run.py --mode gpu` 中显示 `matmul 多块，使用默认调度`”时，实验确认了两项关键事实：

1. **`run.py` 原地修改缺陷**：在 `build(mod, arch)` 调用前后检查 `PrimFunc` 块数发现，**构建前 `v0` 用例 4 为 `(64, 64, 0)`（全部单块，含 8 个 `matmul`）**；调用 DLight 后原地变为 **`(64, 56, 8)`（8 个 `matmul` 全部被改写为多块）**。`run.py` 先用 `mod` 构建 `tvm_base`，再将同一个被改写的 `mod` 传入 `schedule_graph` 构建 `tvm_user`，导致用户 `schedule` 根本无法接管任何 `matmul`。为保证公平对比，本报告所有调度对照均在**独立重新 `lower()` 的干净 `IRModule`** 上执行（不修改随题 `run.py` / `bridge.py`）。
   - 终版显卡复现记录：`[待填入: Section 2 BEFORE/AFTER]`。
2. **DLight 对小内维 `matmul` 的严重过度填充**：检查 DLight 改写后的 `matmul2`（真实形状 `(4064, 2, 2) @ (4064, 2, 4)`，仅 8 个输出、16 次乘加）发现，通用 `dl.gpu.Matmul()` 将其强行填充为 **`32 × 64 × 16`** 分块（`local` 缓冲 `(4064, 32, 64)`、`shared` 缓冲 `(4064, 32, 16)` 与 `(4064, 64, 16)`）：
   - 输出空间膨胀 $\frac{32 \times 64}{2 \times 4} = 256\times$；
   - 乘加量膨胀 $\frac{32 \times 64 \times 16}{2 \times 4 \times 2} = 2048\times$；
   - 大量线程与共享内存仅用于处理补零元素，导致 `matmul2` 成为全图最大瓶颈。

#### （3）尺寸自适应双分支手工调度方案

针对上述诊断，最终 `task.schedule` 仅接管单块 `matmul (SSSR)`，并按输出矩阵行数 `m_dim` 分两支处理：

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

    # 分支 B（较大矩阵，如 16x16）：展平全部输出空间轴 + local 寄存器累加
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

**线程分工与访存映射说明**：
- **分支 A（`m_dim <= 4`）**：每个线程唯一对应一个 `(bg, s)` 输入列位置（`bx * tx + tx_l = bg * s_dim + s`），串行/展开计算该列的全部 $M$ 个输出行（$m = 0,\dots,M-1$）与归约维 $K$（$r = 0,\dots,K-1$）。同一列输入仅读一次即可复用 $M$ 次，且完全消除补零与共享内存同步；因 $M, K \le 4$，展开后乘加总数 $\le 16$，寄存器压力极低。
- **分支 B（`m_dim > 4`，如 $16 \times 16$）**：若仍将全部 16 行塞进单线程，对于输出总量仅 8192 的用例 2/3，总线程数骤降至 $8192 / 16 = 512$（`tx=256` 仅启动 2 个 Block，绝大多数 SM 空闲），同时 $16\times 16 = 256$ 次展开造成寄存器压力激增。因此分支 B 改用**每线程计算 1 个输出元素 `(bg, m, s)`**，通过 `cache_write("local")` 将归约累加保留在线程寄存器中，归约完成后一次性写回全局显存，保持高并行度与良好 SM 占用率。

**调度前后关键 TensorIR 对照**：`[待填入: 从 report_data.txt Section 2 粘贴 case 2 / case 3 关键 matmul BEFORE/AFTER IR]`

#### （4）五-3 实测结果（终版数据，干净 `IRModule` 同图公平对比）

| 算法图 | 用例 | $(B, N)$ | `tvm_base` (DLight) | `tvm_user` (手工调度) | 调度加速比 | `max_abs` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `v0` (Radix-2) | 1 | $(8, 64)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| `v0` (Radix-2) | 2 | $(128, 64)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| `v0` (Radix-2) | 3 | $(16, 512)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| `v0` (Radix-2) | 4 | $(127, 256)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| `task.Fast` (Radix-16) | 0 | $(1, 4)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| `task.Fast` (Radix-16) | 1 | $(8, 64)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| `task.Fast` (Radix-16) | 2 | $(128, 64)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| `task.Fast` (Radix-16) | 3 | $(16, 512)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| `task.Fast` (Radix-16) | 4 | $(127, 256)$ | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |

#### （5）用例 2 与用例 3 加速比差异分析（输出同为 8192）

用例 2 $(B=128, N=64, L=6)$ 与用例 3 $(B=16, N=512, L=9)$ 输出元素数同为 $8192$，但单帧长度相差 8 倍。两者的调度加速比并不接近（终版数据复核：`[待填入]`；前期 T4 参考：`task.Fast` 下用例 2 为 **1.16×**、用例 3 为 **0.99×**；`v0` 下用例 2 为 **1.57×**、用例 3 为 **1.40×**），原因可从代码结构与硬件行为两层解释：

1. **分段形状与分支命中差异**：`task.Fast`（$r=4$）在用例 2 上分段为 $4 + 2$，第 2 步 `m_dim = 4, s_dim = 16` 正好命中分支 A（`col_per_thread`），直接消除 DLight 对小矩阵的无效填充；而用例 3 分段为 $4 + 4 + 1$，前两步 `m_dim = 16` 占主要耗时（分支 B 仅维持与 DLight 相近的占用率），第 3 步虽然 `m_dim = 2`，但其 `s_dim = 256` 足够大，DLight 本身浪费相对较少。
2. **绝对耗时差异**：即便输出同为 8192 个元素，用例 3 仍比用例 2 慢（终版比值：`[待填入]`），直接源于 $L=9$ 比 $L=6$ 多出 1 个变换阶段（多 50% 的算子调用与额外一次 `kron2` 权重构造），且 `step` 跨度更大导致缓存局部性下降。
3. **结合终版 Profiler 数据的补充解释**：`[待填入: Section 3C task.Fast case 2/3/4 画像]`。

---

## 3. 拓展研究

### 3.1 研究问题与选择动机

基础任务分别优化了“算法复杂度（$O(BN^2) \to O(BN\log N)$）”和“单图 GPU 调度”，但并未回答三个对真实编译器性能至关重要的交叉问题：

1. **分解粒度问题（Radix-$2^r$ 权衡）**：固定基数 $r = 1, 2, 3, 4, 5$ 时，增大 $r$ 会减少内核启动次数并提高矩阵算术强度，但也会指数放大矩阵规模 $2^r \times 2^r$ 与权重合并开销。最佳拐点在哪里？
2. **内存布局与跨步访存问题（4D 广播 vs 位循环移位 2D）**：随着层数 $k$ 升高，蝶形跨度 $2^k$ 不断增大。主动做一次位重排/转置把待处理位搬到最后一维，转成纯 2D `matmul`（`(-1, M) @ W.T`），究竟何时能跑赢 4D 广播？尤其当 $N$ 扩大到超过 L1/Shared Memory 容量（如 $N = 2048, 4096, 16384$）时是否出现拐点？
3. **调度策略与形状耦合的反转现象**：为什么同一套 `col_per_thread` 策略在 `M=2` 时带来数倍加速，而在 `M=16` 时却反而严重退化？

### 3.2 预期现象（实验前假设）

- **假设 H1**：随 $r$ 从 $1$ 增至 $4$，因层数下降与规避小矩阵过度填充，耗时单调大幅下降；但 $r = 5$（$32 \times 32$）在 $L$ 较小的用例上可能因 FLOPs 翻倍与多余构造开销出现回升。
- **假设 H2**：当 `step` 较小时 2D 位循环移位（`permute` + 2D `matmul`）能绕开 DLight 对 3D 批量 `matmul` 的低效调度而占优；但在小 $N$（单帧 $\le 2$ KB）且 $r=4$ 时，额外转置带来的访存开销可能得不偿失；到 $N \ge 4096$ 后重排收益预计重新显现。
- **假设 H3**：`col_per_thread` 的最优性受“寄存器压力 vs SM 占用率”双重约束，会在 $M$ 增大时发生从大赚到大亏的反转。

### 3.3 对照实验设计与结果

所有对照实验均在同一台 GPU、相同输入与 `seed=2026` 下执行，先通过 FP64 参考值精度校验再计时（对于 $N \ge 2048$ 采用 $O(BN\log N)$ 的 FP64 递推参考值以避免 $N \times N$ 矩阵内存溢出）。

#### （1）实验 3A：分解粒度 Radix-$2^r$（$r = 1\dots 5$）横评

| 基数 | 用例 2 `fns` / `base` / `user` | 用例 3 `fns` / `base` / `user` | 用例 4 `fns` / `base` / `user` |
| :---: | :---: | :---: | :---: |
| `r=1 (M=2)` | `[待填入]` | `[待填入]` | `[待填入]` |
| `r=2 (M=4)` | `[待填入]` | `[待填入]` | `[待填入]` |
| `r=3 (M=8)` | `[待填入]` | `[待填入]` | `[待填入]` |
| `r=4 (M=16)` | `[待填入]` | `[待填入]` | `[待填入]` |
| `r=5 (M=32)` | `[待填入]` | `[待填入]` | `[待填入]` |

#### （2）实验 3B：大尺寸 $N$ 缓存与布局拐点（位循环移位 2D vs 4D vs Radix-16）

| 形状 $(B, N, L)$ | `v0_radix2` | `v4_radix2_2dperm` | `v8_radix16` | `v9_radix4_2dperm` |
| :---: | :---: | :---: | :---: | :---: |
| `(16, 512, 9)` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| `(8, 2048, 11)` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| `(4, 4096, 12)` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |
| `(2, 16384, 14)` | `[待填入]` | `[待填入]` | `[待填入]` | `[待填入]` |

#### （3）实验 3C：前期系统扫参（归档证据，T4 `sm_75`）

前期两轮扫参已验证了若干关键反例与反转现象（完整日志见 `sweep_clean.txt` 与 `sweep_r2_results.txt`）：
- **显式切片展开 vs `matmul`**：将每层拆成切片/`mul`/`add`/`cat`（纯 `SSSS`）在 T4 上耗时 **689.6 / 976.0 / 900.4 µs**，比 `v0_matmul_base` 慢 **1.6×～4.3×**，且纯展平调度的收益不超过 1.04×；直接印证了在 `PrimFunc` 边界固定的约束下，源头算子紧凑度远高于局部标量调度。
- **消除 `take` 索引尝试（负结果）**：将 `w[k]` 改为 `w.unbind(0)` 或切片 `w[k:k+1]` 虽消除了 `topi` 越界检查告警，但因额外增加 6～9 个 `PrimFunc` 导致用例 2/3 耗时反而增加约 4%～6%。
- **`col_per_thread` 反转**：在 `v0`（`M=2`）上相对 DLight 达到 **1.57× / 1.40× / 3.98×**，但在 `v8`（`M=16`）上暴跌至 **0.48× / 0.59× / 0.54×**，直接验证了假设 H3。

### 3.4 结论适用边界与待解释现象

- **适用条件**：固定 $r=4$ 的优势与 `m_dim <= 4` 分支的收益高度依赖于 **GPU 算力规模、SM 数量及 DLight 默认分块规则**；在超大 $B$、极大 $N$ 或更高算力显卡（如 A100/L4）上，最优 $r$ 与线程块大小可能发生偏移（以终版数据为准）。
- **仍需进一步验证的问题**：`[待填入: 结合 report_data.txt 3A/3B/3C 的新异常点或与假设不符的现象补写]`。

---

## 4. 总结与展望

### 4.1 主要结论

1. **算法决定下限，编译/图结构决定实测上限**：将复杂度从 $O(N^2 L + BN^2)$ 降至 $O(BN\log N)$ 并固定 $r=4$ 合并基数，可在保持渐近最优的同时显著压低核函数启动次数与小矩阵填充浪费。
2. **必须用实测推翻直觉**：前期曾误判 `v0` 的耗时主要来自“Kernel 启动费”，也误判 `reshape` 占用了 GPU 时间；通过控制变量对照与 CUPTI Profiler 画像逐一证伪后，才锁定真正病灶——DLight 对小内维 `matmul` 的 $32\times 64\times 16$ 过度填充，以及 `run.py` 先调用 `build(mod)` 导致 `mod` 被原地改写的问题。
3. **没有通吃所有形状的单一调度**：`col_per_thread` 在 `M=2` 大杀四方却在 `M=16` 严重拖后腿，按矩阵规模与并行度自适应分派才是稳健方案。

### 4.2 经验与教训

- **控制变量与干净反馈环**：早期用人工逐轮传回单一结果效率极低；改为批量扫参脚本（独立 `try/except`、自动落盘纯文本结果）后，单轮即可验证数十组假设并避免主观猜测。
- **注意模块缓存与脚本副作用**：Jupyter/Colab 会缓存 `import task`，需显式 `importlib.reload`；框架中重复复用同一个 `IRModule` 易被前序优化 Pass 原地污染。

### 4.3 展望

1. **消除剩余非 `matmul` 开销**：在 `v8` 中，`take`、`broadcast_to` 与 `kron2` 乘法已占到相当比重；若课程框架放宽 `PrimFunc` 融合边界（如引入算子融合或手写单融合 CUDA Kernel，在一块 Shared Memory 内连续完成全部层变换），理论上可将 `N <= 512` 的整图压至数微秒级（逼近单次 Kernel 启动下限）。
2. **更精细的 `r=4` 调度**：针对 $16 \times 16$ 阶段尝试 $m\_\text{tile} = 2/4$（折中 `col_per_thread` 复用与高 SM 占用率）以及共享内存缓存小权重表 $\widetilde{W}$，进一步压低 `case 3` 延迟。
3. **多架构迁移验证**：在 `sm_80` / `sm_86` / `sm_89` 等不同代际 GPU 上自动搜索最佳基数 $r$ 与线程映射阈值。

---

## 复现指南与资料来源

- **代码仓库**：`https://github.com/altgoLu/mlc-lab`（仅修改 `task.py`；保留原版 `bridge.py` 与 `run.py`）。
- **核心复现命令**（在白名单显卡 `sm_80` / `sm_86` / `sm_89` 上执行）：
  ```bash
  python run.py --case 0 --mode cpu
  python run.py --case 2 --mode ir
  python run.py --case 3 --mode ir
  python experiments/collect_report_data.py
  ```
- **资料来源**：随题文档《机器学习编译_探究实验题面.md》《工具说明.md》及配套代码 `bridge.py`、`run.py`；TVM 0.26 `s_tir.Schedule` 与 DLight 官方接口。
