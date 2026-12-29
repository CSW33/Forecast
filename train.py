"""Pretrain Forecast on packed token shards with optional torchrun data parallelism."""

import argparse
import math
import os
import random
import tempfile
from bisect import bisect_right
from contextlib import nullcontext
from dataclasses import asdict
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint

from forecast import ForecastConfig, ForecastLM


class TrainingLoss(torch.nn.Module):
    """Sum over targets so a partial final batch has the correct weight."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        if model.backend == "fla":
            from fla.modules.fused_linear_cross_entropy import FusedLinearCrossEntropyLoss

            self.criterion = FusedLinearCrossEntropyLoss(reduction="sum")

    def forward(self, ids, targets):
        if self.model.backend == "torch":
            logits, _ = self.model(ids, return_state=False)
            return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum")
        h = self.model.emb(ids)
        for layer in self.model.layers:
            h, _ = checkpoint(
                layer, h, return_state=False, use_reentrant=False, preserve_rng_state=False
            )
        return self.criterion(
            self.model.norm(h).bfloat16(), targets, self.model.emb.weight.bfloat16()
        )


class TokenStream:
    """One pass in shuffled blocks of 256 sequences, independent of the number of workers."""

    def __init__(self, directory, length, seed):
        self.files = sorted(directory.glob("*.u16"))
        if not self.files:
            raise FileNotFoundError(f"No *.u16 files in {directory}")
        sizes = [f.stat().st_size for f in self.files]
        if any(size % 2 for size in sizes):
            raise ValueError("Truncated uint16 shard")
        self.ends = list(accumulate(size // 2 for size in sizes))
        self.length = length
        self.rows = (self.ends[-1] - 1) // length
        self.starts = list(range(0, self.rows, 256))
        random.Random(f"fineweb-v1/{seed}/0").shuffle(self.starts)
        self.boundaries = list(accumulate(min(256, self.rows - start) for start in self.starts))

        self.shard = lru_cache(maxsize=4)(self._map)

    @staticmethod
    def _map(path):
        return np.memmap(path, dtype="<u2", mode="r")

    def batch(self, start, rows, targets):
        # Consecutive rows share their boundary token, so every target is counted once.
        batch = np.zeros((rows, self.length + 1), dtype=np.int64)
        for j in range(math.ceil(targets / self.length)):
            block = bisect_right(self.boundaries, start + j)
            prev = self.boundaries[block - 1] if block else 0
            offset = (self.starts[block] + start + j - prev) * self.length
            dest = batch[j]
            while len(dest):
                i = bisect_right(self.ends, offset)
                pos = offset - (self.ends[i - 1] if i else 0)
                n = min(len(dest), self.ends[i] - offset)
                dest[:n] = self.shard(self.files[i])[pos : pos + n]
                dest = dest[n:]
                offset += n
        x = torch.from_numpy(batch[:, :-1].copy())
        y = torch.from_numpy(batch[:, 1:].copy())
        y.view(-1)[targets:] = -100
        return x, y


def learning_rate(args, step):
    warm = math.ceil(args.warmup_tokens / args.global_batch_tokens)
    end = math.ceil(args.total_tokens / args.global_batch_tokens)
    if step <= warm:
        return args.lr * step / warm
    first = max(1, warm)
    progress = (step - first) / max(1, end - first)
    return args.lr * (1 - 0.45 * (1 - math.cos(math.pi * progress)))


def train(args, config, rank, world, device):
    length, batch = args.seq_len, args.global_batch_tokens
    if batch % (world * length):
        raise ValueError("--global-batch-tokens must be divisible by world size times --seq-len")
    rows = batch // (world * length)
    if rows % args.batch_size:
        raise ValueError("--batch-size must divide the number of sequences per worker")
    steps = math.ceil(args.total_tokens / batch)
    stop = args.stop_step if args.stop_step is not None else steps
    if not 1 <= stop <= steps:
        raise ValueError(f"--stop-step must be between 1 and {steps}")
    data = TokenStream(args.data, length, args.seed)
    if min(stop * batch, args.total_tokens) > data.rows * length:
        raise ValueError(
            f"One pass supplies only {data.rows * length:,} targets in complete sequences"
        )

    # Keep the schedule and the sample order fixed across restarts.
    fields = ("seed", "seq_len", "global_batch_tokens", "total_tokens", "warmup_tokens", "lr")
    recipe = {k: getattr(args, k) for k in fields}
    recipe.update(model=asdict(config), shards=[(p.name, n) for p, n in zip(data.files, data.ends)])
    path = args.output / "latest.pt"
    if path.exists() and not args.resume:
        raise FileExistsError(f"{path} exists. Use --resume or choose a new output directory.")
    torch.manual_seed(args.seed)
    with torch.device(device):
        model = ForecastLM(config, backend=args.backend)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
        fused=device.type == "cuda",
    )
    first = 1
    if args.resume:
        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if ckpt["recipe"] != recipe:
            raise ValueError("Checkpoint configuration or shard layout changed")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        first = ckpt["step"] + 1
        del ckpt
        if first > stop:
            raise ValueError("Checkpoint has already reached the requested step")

    net = TrainingLoss(model)
    if world > 1:
        devices = [device.index] if device.type == "cuda" else None
        net = DDP(net, device_ids=devices, gradient_as_bucket_view=True)

    for step in range(first, stop + 1):
        seen = (step - 1) * batch
        wanted = min(batch, args.total_tokens - seen)
        local = max(0, min(rows * length, wanted - rank * rows * length))
        x, y = data.batch(seen // length + rank * rows, rows, local)
        x, y = x.to(device), y.to(device)
        lr = learning_rate(args, step)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        nll = torch.zeros((), device=device)
        for i in range(0, rows, args.batch_size):
            end = i + args.batch_size
            sync = nullcontext() if world == 1 or end == rows else net.no_sync()
            with sync:
                with torch.autocast(
                    device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                    cache_enabled=False,
                ):
                    loss = net(x[i:end], y[i:end])
                # DDP averages gradients. Empty workers on the final step contribute zero.
                (loss * (world / wanted)).backward()
                nll += loss.detach()
                del loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == first or step % 10 == 0 or step == stop:
            if world > 1:
                dist.all_reduce(nll)
            if rank == 0:
                print(
                    f"step {step}/{steps}  tokens {seen + wanted}  lr {lr:.4g}  loss {nll.item() / wanted:.5f}",
                    flush=True,
                )
        if step % args.save_interval == 0 or step == stop:
            if rank == 0:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                torch.save(
                    {
                        "step": step,
                        "recipe": recipe,
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                    },
                    tmp,
                )
                tmp.replace(path)
            if world > 1:
                dist.barrier()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, help="Directory of *.u16 files in lexical order")
    p.add_argument("--output", type=Path, default=Path("checkpoints"))
    p.add_argument("--backend", choices=("fla", "torch"), default="fla")
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=1, help="Sequences per microbatch per worker")
    p.add_argument("--global-batch-tokens", type=int, default=524288)
    p.add_argument("--total-tokens", type=int, default=100_000_000_000)
    p.add_argument("--warmup-tokens", type=int, default=1_000_000_000)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--save-interval", type=int, default=1000)
    p.add_argument(
        "--stop-step", type=int, help="Stop early without changing the learning rate schedule"
    )
    p.add_argument("--resume", action="store_true", help="Continue from latest.pt in --output")
    p.add_argument("--smoke-test", action="store_true", help="Two CPU updates on synthetic data")
    args = p.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() if args.smoke_test else nullcontext() as temp:
        if args.smoke_test:
            if args.data or args.resume or args.stop_step is not None:
                p.error("--smoke-test uses its own data and two fresh steps")
            args.data = args.output = Path(temp)
            args.backend = "torch"
            args.seq_len, args.batch_size = 16, 1
            args.global_batch_tokens = 128
            args.total_tokens, args.warmup_tokens = 141, 128
            config = ForecastConfig(
                d_model=64,
                n_heads=2,
                head_dim=32,
                intermediate_size=128,
                n_layers=1,
                vocab_size=128,
            )
            ids = np.random.default_rng(args.seed).integers(0, 128, 257, dtype="<u2")
            ids[:11].tofile(args.data / "0.u16")
            ids[11:].tofile(args.data / "1.u16")
            device = torch.device("cpu")
        else:
            if not args.data:
                p.error("--data is required for pretraining")
            config = ForecastConfig()
            device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
            torch.cuda.set_device(device)
        if (
            min(
                args.seq_len, args.batch_size, args.global_batch_tokens, args.lr, args.save_interval
            )
            <= 0
        ):
            p.error("Lengths, batch sizes, learning rate and save interval must be positive")
        if not 0 <= args.warmup_tokens < args.total_tokens:
            p.error("Require 0 <= warmup tokens < total tokens")
        if world > 1:
            dist.init_process_group("gloo" if args.smoke_test else "nccl")
        try:
            train(args, config, rank, world, device)
        finally:
            if world > 1:
                dist.destroy_process_group()


if __name__ == "__main__":
    main()
