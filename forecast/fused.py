"""Fused input preparation for stateless Forecast training with Triton."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _inputs(
    X,
    M,
    Y,
    G,
    Q,
    K,
    V,
    R,
    N,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    SB: tl.constexpr,
    ST: tl.constexpr,
    SH: tl.constexpr,
    SD: tl.constexpr,
    YB: tl.constexpr,
    YT: tl.constexpr,
    YH: tl.constexpr,
    YD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    t = i // H % T
    b = i // H // T
    h = i % H
    d = tl.arange(0, D)[None, :]
    valid = (i < N)[:, None]
    off = i[:, None] * D + d
    addr = (b * SB + t * ST + h * SH)[:, None] + d * SD
    x = tl.load(X + addr, valid, 0.0).to(tl.float32)
    m = tl.load(M + addr - ST, valid & (t > 0)[:, None], 0.0).to(tl.float32)
    y = tl.load(Y + (b * YB + t * YT + h * YH)[:, None] + d * YD, valid, 0.0).to(tl.float32)
    g = tl.load(G + i, i < N, 0.0)
    # Keep the eager low precision boundaries at SiLU and subtraction.
    code = (x * tl.sigmoid(x)).to(X.dtype.element_ty).to(tl.float32)
    norm = tl.sqrt(tl.sum(code * code, 1))
    q = code / tl.maximum(norm, 1.0e-6)[:, None]
    r = (y - m).to(Y.dtype.element_ty)
    tl.store(Q + off, q, valid)
    # Every last query initializes the first key of its OWN sequence to zero.
    dest = tl.where(t + 1 < T, i + H, i - (T - 1) * H)
    tl.store(K + dest[:, None] * D + d, tl.where((t + 1 < T)[:, None], q, 0.0), valid)
    tl.store(V + off, tl.exp(g)[:, None] * r.to(tl.float32), valid)
    tl.store(R + off, r, valid)


@triton.jit
def _back(
    X,
    G,
    R,
    DQ,
    DK,
    DV,
    DR,
    DX,
    DM,
    DY,
    DG,
    N,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    SB: tl.constexpr,
    ST: tl.constexpr,
    SH: tl.constexpr,
    SD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    t = i // H % T
    b = i // H // T
    d = tl.arange(0, D)[None, :]
    valid = (i < N)[:, None]
    off = i[:, None] * D + d
    addr = (b * SB + t * ST + (i % H) * SH)[:, None] + d * SD
    x = tl.load(X + addr, valid, 0.0).to(tl.float32)
    sig = tl.sigmoid(x)
    code = (x * sig).to(X.dtype.element_ty).to(tl.float32)
    norm = tl.sqrt(tl.sum(code * code, 1))
    denom = tl.maximum(norm, 1.0e-6)
    unit = code / denom[:, None]
    dq = tl.load(DQ + off, valid, 0.0)
    dk = tl.load(DK + off + H * D, valid & (t + 1 < T)[:, None], 0.0)
    du = (dq + dk).to(tl.float32)
    dot = tl.where(norm >= 1.0e-6, tl.sum(unit * du, 1), 0.0)
    dc = ((du - unit * dot[:, None]) / denom[:, None]).to(X.dtype.element_ty)
    dx = dc.to(tl.float32) * sig * (1.0 + x * (1.0 - sig))
    tl.store(DX + off, dx, valid)
    rho = tl.exp(tl.load(G + i, i < N, 0.0))
    r = tl.load(R + off, valid, 0.0).to(tl.float32)
    dv = tl.load(DV + off, valid, 0.0).to(tl.float32)
    dr = tl.load(DR + off, valid, 0.0)
    dy = dr + (rho[:, None] * dv).to(R.dtype.element_ty)
    tl.store(DY + off, dy, valid)
    prev = tl.where(t > 0, i - H, i + (T - 1) * H)
    tl.store(DM + prev[:, None] * D + d, tl.where((t > 0)[:, None], -dy, 0.0), valid)
    tl.store(DG + i, rho * tl.sum(r * dv, 1), i < N)


class PrepareScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, m, y, g):
        b, t, h, d = x.shape
        if not (
            x.shape == m.shape == y.shape
            and x.stride() == m.stride()
            and x.dtype == m.dtype == y.dtype
            and x.dtype in (torch.bfloat16, torch.float32)
            and g.shape == (b, t, h)
            and g.dtype == torch.float32
            and g.is_contiguous()
            and d in (64, 128)
            and t > 0
        ):
            raise ValueError(
                "Expected matching address and prediction tensors, 64/128 channels and dense FP32 log decay"
            )
        q, k, v, r = [x.new_empty(x.shape) for _ in range(4)]
        _inputs[(triton.cdiv(g.numel(), 8),)](
            x, m, y, g, q, k, v, r, g.numel(), t, h, d, *x.stride(), *y.stride(), 8
        )
        ctx.save_for_backward(x, g, r)
        return q, k, v, r

    @staticmethod
    def backward(ctx, dq, dk, dv, dr):
        x, g, r = ctx.saved_tensors
        _, t, h, d = x.shape
        dx, dm, dy = [torch.empty_like(r) for _ in range(3)]
        dg = torch.empty_like(g)
        _back[(triton.cdiv(g.numel(), 8),)](
            x,
            g,
            r,
            dq.contiguous(),
            dk.contiguous(),
            dv.contiguous(),
            dr.contiguous(),
            dx,
            dm,
            dy,
            dg,
            g.numel(),
            t,
            h,
            d,
            *x.stride(),
            8,
        )
        return dx, dm, dy, dg


@triton.jit
def _packed(Z, W, A, M, T, H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr):
    # Directly address the [A,M,Y] QKV projection, keeping the original head order.
    j = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    t = j * BT + tl.arange(0, BT)
    d = tl.arange(0, D)
    base = (b * T + t)[:, None] * (3 * H * D) + h * 3 * D + d[None, :]
    dest = (b * T + t)[:, None] * (H * D) + h * D + d[None, :]
    for c in tl.static_range(2):
        val = tl.full((BT, D), 0.0, tl.float32)
        for k in tl.static_range(4):
            i = k - 3
            z = tl.load(Z + base + c * D + i * 3 * H * D, ((t + i >= 0) & (t < T))[:, None], 0.0)
            w = tl.load(W + (h * 2 * D + c * D + d) * 4 + k)
            val += z.to(tl.float32) * w[None, :]
        if c == 0:
            tl.store(A + dest, val, (t < T)[:, None])
        else:
            tl.store(M + dest, val, (t < T)[:, None])


@triton.jit
def _packed_grad(Z, W, DA, DM, DY, DZ, DW, T, H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr):
    j = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    t = j * BT + tl.arange(0, BT)
    d = tl.arange(0, D)
    src = (b * T + t)[:, None] * (H * D) + h * D + d[None, :]
    dst = (b * T + t)[:, None] * (3 * H * D) + h * 3 * D + d[None, :]
    valid = (t < T)[:, None]
    # Reassemble all three gradients in the projection's native layout.
    tl.store(DZ + dst + 2 * D, tl.load(DY + src, valid, 0.0), valid)
    for c in tl.static_range(2):
        val = tl.full((BT, D), 0.0, tl.float32)
        x = tl.load(Z + dst + c * D, valid, 0.0).to(tl.float32)
        for i in tl.static_range(4):
            if c == 0:
                dy = tl.load(DA + src + i * H * D, (t + i < T)[:, None], 0.0).to(tl.float32)
            else:
                dy = tl.load(DM + src + i * H * D, (t + i < T)[:, None], 0.0).to(tl.float32)
            w = tl.load(W + (h * 2 * D + c * D + d) * 4 + 3 - i)
            val += dy * w[None, :]
            ix = ((b * tl.num_programs(0) + j) * 4 + 3 - i) * 2 * H * D + h * 2 * D + c * D + d
            tl.store(DW + ix, tl.sum(x * dy, 0))
        tl.store(DZ + dst + c * D, val, valid)


class PackedConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, w):
        b, t, width = z.shape
        h, d = 16, 128
        if not (
            z.is_cuda
            and z.device == w.device
            and z.dtype in (torch.bfloat16, torch.float32)
            and b > 0
            and t > 0
            and width == 3 * h * d
            and w.shape == (2 * h * d, 1, 4)
        ):
            raise ValueError("Expected dense [B,T,6144] and [4096,1,4] on one CUDA device")
        assert z.is_contiguous() and w.is_contiguous() and w.dtype == torch.float32
        a, m = [z.new_empty((b, t, h, d)) for _ in range(2)]
        _packed[(triton.cdiv(t, 32), h, b)](z, w, a, m, t, h, d, 32, num_warps=4)
        ctx.save_for_backward(z, w)
        return a, m, z.view(b, t, h, 3 * d)[..., 2 * d :]

    @staticmethod
    def backward(ctx, da, dm, dy):
        z, w = ctx.saved_tensors
        b, t, _ = z.shape
        h, d = 16, 128
        dz = torch.empty_like(z)
        nt = triton.cdiv(t, 32)
        dw = w.new_empty((b * nt, 4, 2 * h * d))
        _packed_grad[(nt, h, b)](
            z,
            w,
            da.contiguous(),
            dm.contiguous(),
            dy.contiguous(),
            dz,
            dw,
            t,
            h,
            d,
            32,
            num_warps=4,
        )
        return dz, dw.sum(0).T.contiguous().view_as(w)


@triton.jit
def _post(
    R,
    M,
    DELTA,
    L,
    C,
    W,
    OUT,
    DOUT,
    DR,
    DF,
    DL,
    DC,
    DW,
    N,
    D: tl.constexpr,
    BT: tl.constexpr,
    BACK: tl.constexpr,
):
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, D)
    p = row[:, None] * D + d[None, :]
    mask = (row < N)[:, None]
    r = tl.load(R + p, mask, 0.0).to(tl.float32)
    mean = tl.load(M + p, mask, 0.0).to(tl.float32)
    delta = tl.load(DELTA + p, mask, 0.0).to(tl.float32)
    logits = tl.load(L + row, row < N, 0.0).to(tl.float32)
    channel = tl.load(C + p, mask, 0.0).to(tl.float32)
    w = tl.load(W + d)
    # Explicitly round the same intermediate results as BF16 lerp and sigmoid.
    f = (mean + delta).to(R.dtype.element_ty).to(tl.float32)
    a = tl.sigmoid(logits).to(L.dtype.element_ty).to(tl.float32)
    diff = f - r
    msg = tl.where((a < 0.5)[:, None], r + a[:, None] * diff, f - (1.0 - a)[:, None] * diff)
    msg = msg.to(R.dtype.element_ty).to(tl.float32)
    inv = tl.rsqrt(tl.sum(msg * msg, 1) / D + 1.0e-5)
    unit = msg * inv[:, None]
    gate = tl.sigmoid(channel).to(C.dtype.element_ty).to(tl.float32)
    norm = unit * w[None, :]
    if not BACK:
        # Sole consumer is autocast Linear, so store its BF16 input directly.
        tl.store(OUT + p, norm * gate, mask)
    else:
        grad = tl.load(DOUT + p, mask, 0.0).to(tl.float32)
        dgate = (grad * norm).to(C.dtype.element_ty).to(tl.float32)
        tl.store(DC + p, dgate * gate * (1.0 - gate), mask)
        dn = grad * gate
        tl.store(DW + tl.program_id(0) * D + d, tl.sum(dn * unit, 0))
        du = dn * w[None, :]
        dm = inv[:, None] * (du - unit * (tl.sum(du * unit, 1) / D)[:, None])
        dm = dm.to(R.dtype.element_ty).to(tl.float32)
        tl.store(DF + p, dm * a[:, None], mask)
        tl.store(DR + p, dm * (1.0 - a)[:, None], mask)
        da = tl.sum(
            (dm * diff.to(R.dtype.element_ty).to(tl.float32)).to(R.dtype.element_ty).to(tl.float32),
            1,
        )
        da = da.to(L.dtype.element_ty).to(tl.float32)
        tl.store(DL + row, da * a * (1.0 - a), row < N)


class Readout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, m, delta, mix, c, w):
        if not (
            r.is_cuda
            and r.shape[-1] == 128
            and w.shape == (128,)
            and r.numel() > 0
            and r.dtype in (torch.float32, torch.bfloat16)
            and all(x.device == r.device for x in (m, delta, mix, c, w))
        ):
            raise ValueError("Expected 128-channel post-scan tensors on one CUDA device")
        assert r.shape == m.shape == delta.shape == c.shape and mix.shape == (*r.shape[:-1], 1)
        assert (
            r.dtype == m.dtype == delta.dtype == mix.dtype == c.dtype and w.dtype == torch.float32
        )
        args = tuple(x.contiguous() for x in (r, m, delta, mix, c, w))
        ctx.save_for_backward(*args)
        z = torch.empty_like(args[0])
        n = mix.numel()
        _post[(triton.cdiv(n, 16),)](
            *args, z, None, None, None, None, None, None, n, 128, 16, False
        )
        return z

    @staticmethod
    def backward(ctx, dz):
        args = ctx.saved_tensors
        r, _, _, mix, _, w = args
        n = mix.numel()
        dr, df, dc = [torch.empty_like(r) for _ in range(3)]
        dl = torch.empty_like(mix)
        dw = w.new_empty((triton.cdiv(n, 16), 128))
        _post[(dw.size(0),)](*args, None, dz.contiguous(), dr, df, dl, dc, dw, n, 128, 16, True)
        return dr, df, df, dl, dc, dw.sum(0)


@triton.jit
def _swiglu(U, Y, DY, DU, N, MID: tl.constexpr, BLOCK: tl.constexpr, BACK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    p = idx + idx // MID * MID
    mask = idx < N
    a = tl.load(U + p, mask, 0.0).to(tl.float32)
    b = tl.load(U + p + MID, mask, 0.0).to(tl.float32)
    sig = tl.sigmoid(a)
    act = (a * sig).to(U.dtype.element_ty).to(tl.float32)
    if BACK:
        grad = tl.load(DY + idx, mask, 0.0).to(tl.float32)
        da = (grad * b).to(U.dtype.element_ty).to(tl.float32) * sig * (1.0 + a * (1.0 - sig))
        tl.store(DU + p, da, mask)
        tl.store(DU + p + MID, grad * act, mask)
    else:
        tl.store(Y + idx, act * b, mask)


class SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u):
        assert u.is_contiguous() and u.size(-1) % 2 == 0
        mid = u.size(-1) // 2
        y = u.new_empty((*u.shape[:-1], mid))
        _swiglu[(triton.cdiv(y.numel(), 1024),)](u, y, None, None, y.numel(), mid, 1024, False)
        ctx.save_for_backward(u)
        return y

    @staticmethod
    def backward(ctx, dy):
        (u,) = ctx.saved_tensors
        du = torch.empty_like(u)
        _swiglu[(triton.cdiv(dy.numel(), 1024),)](
            u, None, dy.contiguous(), du, dy.numel(), dy.size(-1), 1024, True
        )
        return du


def fused_forward(layer, x):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    if not (
        x.is_cuda
        and x.dtype == torch.float32
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and layer.norm.eps == 1e-5
        and x.shape[1] > 1
    ):
        raise ValueError("Expected stateless Forecast, FP32 residuals, CUDA BF16 autocast, T>1")
    u = layer.pre(x)
    raw, mean, y = PackedConv.apply(layer.qkv(u), layer.conv.weight)
    decay, strength = layer.gate(u).float().chunk(2, -1)
    channel = layer.out_gate(u).view_as(raw)
    mix = F.linear(u, layer.mix_weight).unsqueeze(-1)
    g = -F.softplus(decay - 7.0)
    q, k, v, r = PrepareScan.apply(raw, mean, y, g)
    delta, _ = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=strength.sigmoid(),
        scale=1.0,
        initial_state=None,
        output_final_state=False,
    )
    z = Readout.apply(r, mean, delta, mix, channel, layer.norm.weight)
    x = x + layer.out(z.flatten(-2))
    return x + layer.down(SwiGLU.apply(layer.up(layer.post(x)))), None
