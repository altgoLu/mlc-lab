# 机器学习编译 · 实验丙（灯阵控制信号变换）

本目录是实验丙的独立工作仓库。核心规则：**只编辑 `task.py`**，不要改动 `bridge.py` 和 `run.py`。

## 目录结构

| 文件 | 作用 |
| :--- | :--- |
| `task.py` | **唯一需要修改的文件**（实现 `Plain`、`Fast` 和 GPU `schedule`） |
| `bridge.py` | PyTorch 2.8 → Relax → TensorIR 导入、调用 `schedule` 并编译 |
| `run.py` | 生成测试数据、FP64 参考校验、分轮计时与加速比输出 |
| `工具说明.md` | 课程随题工具说明 |
| `机器学习编译_探究实验题面.md` | 完整题面与评分要求 |

## 环境要求

- Python 3.12
- NumPy
- PyTorch 2.8（GPU 实验需与驱动匹配的 CUDA 版）
- 课程 TVM：`apache-tvm==0.26.0`（GPU 实验需支持 CUDA）

> ⚠️ **关于 Colab GPU 型号的关键提醒**
>
> `run.py` 中的 `--arch` 只允许 `sm_80`、`sm_86`、`sm_89`，并且会校验是否与当前显卡一致：
> - Colab **L4** → `--arch sm_89`（可直接运行）
> - Colab **A100** → `--arch sm_80`（可直接运行）
> - Colab **免费版 T4** → 算力为 `sm_75`，不在 `run.py` 允许列表里，运行 `--mode gpu` 会报错。若要用 GPU 计时，请优先选 **L4** 或 **A100**。

## 在 Google Colab 上运行

### 1. 选择运行时并检查 GPU

在 Colab 菜单选择：**运行时 → 更改运行时类型 → 硬件加速器（优先 L4 或 A100）**，然后在单元格运行：

```bash
!nvidia-smi
!python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'cap:', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)"
```

根据 `cap` 确定 `--arch`：
- `(8, 0)` → `sm_80`（A100）
- `(8, 6)` → `sm_86`（RTX 3090）
- `(8, 9)` → `sm_89`（L4 / RTX 4090）

### 2. 获取代码

**方式 A：从你的 Git 仓库克隆（推荐）**

```bash
!git clone <你的仓库URL> mlc-exp
%cd mlc-exp
```

**方式 B：直接上传或挂载 Google Drive**

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/mlc-exp
```

### 3. 安装依赖

```bash
!python -m pip install -q numpy apache-tvm==0.26.0
# 如需确认 TVM 是否支持 CUDA：
!python -c "import tvm; print('tvm:', tvm.__version__, 'cuda:', tvm.cuda(0).exist)"
```

> 如果 Colab 预装的 PyTorch 版本不是 2.8，且导出/编译报版本兼容问题，再按 CUDA 环境安装 `torch==2.8.0`：
> ```bash
> # 示例（按 Colab 实际 CUDA 版本调整 cuXXX）
> !python -m pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
> ```

### 4. 按阶段运行

先完成 `task.py` 中的 `Plain.forward` 和 `Fast.forward`（`schedule` 先保持 `return False`）。

```bash
# 1) CPU 校验与基准计时（用例 0：B=1, N=4）
!python run.py --case 0 --mode cpu

# 2) 导出并查看 TensorIR（确认可调度函数与循环轴特征）
!python run.py --case 1 --mode ir
!python run.py --case 2 --mode ir

# 3) 仅编译两张 TVM 图（以 L4 为例；A100 改为 sm_80）
!python run.py --case 4 --mode compile --arch sm_89

# 4) GPU 校验并对比 4 个版本（torch_plain / torch_fast / tvm_base / tvm_user）
!python run.py --case 1 --mode gpu --arch sm_89 --repeat 10
!python run.py --case 2 --mode gpu --arch sm_89 --repeat 10
!python run.py --case 3 --mode gpu --arch sm_89 --repeat 10
!python run.py --case 4 --mode gpu --arch sm_89 --repeat 10
```

自定义尺寸测试（按 `B N` 顺序，且 `N` 必须为大于 1 的 2 的幂）：

```bash
!python run.py --shape 31 128 --seed 51 --mode cpu
```

## 测试用例速查

| 用例 | $B$ | $N$ | $L$ | 用途 |
| ---: | ---: | ---: | ---: | :--- |
| 0 | 1 | 4 | 2 | 调试 |
| 1 | 8 | 64 | 6 | 性能测试 |
| 2 | 128 | 64 | 6 | 性能测试（帧多、单帧短，输出 8192） |
| 3 | 16 | 512 | 9 | 性能测试（帧少、单帧长，输出 8192） |
| 4 | 127 | 256 | 8 | 性能测试（非 2 的幂帧数） |

## 输出指标说明

- `ok`: 是否所有元素都满足 $|Y - Y^{\mathrm{ref}}| \le 10^{-4} + 10^{-4}|Y^{\mathrm{ref}}|$
- `max_abs` / `rmse`: 相对 FP64 参考值的最大绝对误差和均方根误差
- `median_us` / `iqr_us`: 9 轮（每轮 `repeat` 次）轮均值的中位数与四分位距（微秒）
- `speedup`: 相对于同阶段基线的加速比（`torch_fast` 对 `torch_plain`，`tvm_user` 对 `tvm_base`；**两个阶段的加速比不能直接相乘**）
