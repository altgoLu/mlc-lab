import torch


def _kron2(a, b):
    m, n = a.shape
    p, q = b.shape
    return (a.unsqueeze(1).unsqueeze(3) * b.unsqueeze(0).unsqueeze(2)).reshape(m * p, n * q)


def _fused_w(w, k, chunk):
    mat = w[k]
    for d in range(1, chunk):
        mat = _kron2(w[k + d], mat)
    return mat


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


class Fast(torch.nn.Module):
    def forward(self, x, w):
        # 固定基数 r=4（最多合并 4 个二进制位为 16x16 矩阵），复杂度仍为 O(B N log N)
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


def schedule(name, sch, block, dims, axes):
    # 由 bridge.py 逐个调用；仅接管单块 matmul (SSSR)
    if not (name.startswith("matmul") and axes == "SSSR"):
        return False

    bg_dim, m_dim, s_dim, _ = dims
    if m_dim <= 4:
        # 小矩阵（M<=4，如 2x2 / 4x4）：每线程负责同列 (bg, s) 的 M 行，复用输入列并避免 DLight 过度填充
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

    # 较大矩阵（M>4，如 16x16）：展平全部输出空间轴以保持高 SM 占用率，并用 local 缓冲做寄存器累加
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
