"""Forecast with a PyTorch reference recurrence and a parallel FLA scan."""

import json
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ForecastConfig:
    d_model: int = 2048
    n_heads: int = 16
    head_dim: int = 128
    intermediate_size: int = 4928
    n_layers: int = 24
    vocab_size: int = 32000

    def __post_init__(self):
        for field in fields(self):
            size = getattr(self, field.name)
            if type(size) is not int or size <= 0:
                raise ValueError(f"{field.name} must be a positive integer")
        if self.d_model != self.n_heads * self.head_dim:
            raise ValueError("d_model must equal n_heads * head_dim")


def _delay(x, previous):
    return torch.cat((previous, x[:, :-1]), dim=1)


def _torch_scan(address, key, residual, log_rho, gain, matrix, return_state):
    """Correct the preceding forecast, then read at the current address."""
    batch, length, heads, width = address.shape
    if matrix is None:
        matrix = address.new_zeros((batch, heads, width, width), dtype=torch.float32)
    corrections = []
    with torch.autocast(device_type=address.device.type, enabled=False):
        for t in range(length):
            k = key[:, t].float()
            error = residual[:, t].float() - (k.unsqueeze(-2) @ matrix).squeeze(-2)
            update = gain[:, t, :, None] * error
            matrix = log_rho[:, t].exp()[..., None, None] * (
                matrix + k.unsqueeze(-1) * update.unsqueeze(-2)
            )
            q = address[:, t].float()
            corrections.append((q.unsqueeze(-2) @ matrix).squeeze(-2))
    return torch.stack(corrections, dim=1).to(address.dtype), matrix if return_state else None


def _fla_scan(address, key, residual, log_rho, gain, matrix, return_state):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

    single_step = address.shape[1] == 1 and not torch.is_grad_enabled()
    op = fused_recurrent_gated_delta_rule if single_step else chunk_gated_delta_rule
    # FLA decays the matrix before applying the delta rule. Scaling the target
    # by rho yields the same update as decaying both terms in _torch_scan.
    target = (log_rho.exp().unsqueeze(-1) * residual).to(address.dtype)
    return op(
        q=address.contiguous(),
        k=key.contiguous(),
        v=target.contiguous(),
        g=log_rho.contiguous(),
        beta=gain.contiguous(),
        scale=1.0,
        initial_state=matrix,
        output_final_state=return_state,
    )


class ForecastBlock(nn.Module):
    def __init__(self, config, backend):
        super().__init__()
        self.config = config
        self.backend = backend
        d, heads, width = config.d_model, config.n_heads, config.head_dim
        self.pre = nn.RMSNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.gate = nn.Linear(d, 2 * heads)
        self.out_gate = nn.Linear(d, d, bias=False)
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.out = nn.Linear(d, d, bias=False)
        self.post = nn.RMSNorm(d, eps=1e-5)
        self.up = nn.Linear(d, 2 * config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, d, bias=False)
        self.mix_weight = nn.Parameter(torch.zeros(heads, d))

        # Start with a two-token address and a one-token local prediction.
        # All four taps in both branches are trainable.
        with torch.no_grad():
            if backend == "fla":
                from fla.modules import ShortConvolution

                self.conv = ShortConvolution(2 * d, 4, activation=None, bias=False)
            else:
                self.conv = nn.Conv1d(2 * d, 2 * d, 4, groups=2 * d, bias=False)
            weights = self.conv.weight.view(heads, 2, width, 4)
            weights.zero_()
            weights[..., -1] = 1
            weights[:, 0, (width + 1) // 2 :, -1] = 0
            weights[:, 0, (width + 1) // 2 :, -2] = 1

    def _convolve(self, pair, cache, return_state):
        # FLA's single-token convolution mutates its cache. A prefix can be
        # reused for multiple continuations, including differentiable steps.
        if self.backend == "fla" and (pair.shape[1] > 1 or not torch.is_grad_enabled()):
            past = None if cache is None else cache.clone()
            return self.conv(pair, cache=past, output_final_state=return_state)

        if cache is None:
            cache = pair.new_zeros(pair.shape[0], pair.shape[2], 4)
        window = torch.cat((cache, pair.transpose(1, 2)), dim=-1)
        y = F.conv1d(window[..., 1:], self.conv.weight, groups=pair.shape[2])
        return y.transpose(1, 2), window[..., -4:].clone() if return_state else None

    def forward(self, x, state=None, *, return_state=True):
        batch, length, _ = x.shape
        heads, width = self.config.n_heads, self.config.head_dim
        # The fused kernels operate on complete sequences during BF16 pretraining.
        if (
            self.backend == "fla"
            and state is None
            and not return_state
            and (heads, width) == (16, 128)
            and length > 1
            and x.dtype == torch.float32
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        ):
            from .fused import fused_forward

            return fused_forward(self, x)

        u = self.pre(x)
        # Projections are interleaved by head. Only the address and the local
        # prediction pass through the depthwise causal convolution.
        projected = self.qkv(u).view(batch, length, heads, 3 * width)
        pair, observation = projected.split((2 * width, width), dim=-1)
        if state is None:
            matrix = cache = None
            prev_address = prev_mean = torch.zeros_like(observation[:, :1])
        else:
            matrix, prev_address, prev_mean, cache = state
        pair, cache = self._convolve(pair.flatten(-2), cache, return_state)
        raw, mean = pair.view(batch, length, heads, 2 * width).chunk(2, dim=-1)
        decay, strength = self.gate(u).float().chunk(2, dim=-1)
        log_rho = -F.softplus(decay - 7.0)
        gain = strength.sigmoid()
        address = F.normalize(F.silu(raw).float(), dim=-1, eps=1e-6).to(raw.dtype)
        key = _delay(address, prev_address)
        residual = observation - _delay(mean, prev_mean)
        scan = _fla_scan if self.backend == "fla" else _torch_scan
        correction, matrix = scan(address, key, residual, log_rho, gain, matrix, return_state)

        mix = F.linear(u, self.mix_weight).sigmoid().unsqueeze(-1)
        message = torch.lerp(residual, mean + correction, mix)
        z = self.norm(message.to(x.dtype)).flatten(-2)
        x = x + self.out(z * self.out_gate(u).sigmoid())
        left, right = self.up(self.post(x)).chunk(2, dim=-1)
        x = x + self.down(F.silu(left) * right)
        next_state = None
        if return_state:
            next_state = (matrix, address[:, -1:].clone(), mean[:, -1:].clone(), cache)
        return x, next_state


class ForecastLM(nn.Module):
    """Causal LM with a fixed-size per-layer state and tied token embeddings."""

    def __init__(self, config: ForecastConfig, backend="torch"):
        super().__init__()
        if backend not in ("torch", "fla"):
            raise ValueError("backend must be 'torch' or 'fla'")
        self.config = config
        self.backend = backend
        self.emb = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(ForecastBlock(config, backend) for _ in range(config.n_layers))
        self.norm = nn.RMSNorm(config.d_model, eps=1e-5)
        nn.init.normal_(self.emb.weight, std=0.02)

    def hidden(self, ids, state=None, *, return_state=True):
        """Return final hidden vectors and the state for the next chunk."""
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("ids must have shape [batch, length] with length > 0")
        if state is not None and len(state) != len(self.layers):
            raise ValueError("state must have one entry per layer")
        x = self.emb(ids)
        states = []
        for i, layer in enumerate(self.layers):
            previous = None if state is None else state[i]
            x, current = layer(x, previous, return_state=return_state)
            if return_state:
                states.append(current)
        return self.norm(x), tuple(states) if return_state else None

    def forward(self, ids, state=None, last_only=False, *, return_state=True):
        """Return [batch, length, vocab] logits, or [batch, 1, vocab] with last_only."""
        hidden, state = self.hidden(ids, state, return_state=return_state)
        if last_only:
            hidden = hidden[:, -1:]
        return F.linear(hidden, self.emb.weight), state

    @classmethod
    def from_pretrained(cls, path, *, backend="torch", device="cpu", dtype=torch.float32):
        """Load a local config.json and model.safetensors without executing remote code."""
        from safetensors.torch import load_file

        path = Path(path)
        metadata = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if (
            metadata.get("model_type") != "forecast"
            or metadata.get("tie_word_embeddings") is not True
        ):
            raise ValueError("expected a Forecast checkpoint with tied word embeddings")
        config = ForecastConfig(**{f.name: metadata[f.name] for f in fields(ForecastConfig)})
        # Materialize parameters only once, directly from the checkpoint.
        with torch.device("meta"):
            model = cls(config, backend=backend)
        weights = load_file(path / "model.safetensors")
        model.load_state_dict(weights, strict=True, assign=True)
        return model.to(device=device, dtype=dtype).eval()
