"""Run with python -m unittest discover -s tests from the repository root."""

import json
import tempfile
import unittest
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from export import export
from forecast import ForecastConfig, ForecastLM


def reference_logits(model, ids):
    """Evaluate the recurrence directly, carrying the last full prediction."""
    batch, length = ids.shape
    heads, width = model.config.n_heads, model.config.head_dim
    x = model.emb(ids)
    for layer in model.layers:
        u = layer.pre(x)
        projected = layer.qkv(u).view(batch, length, heads, 3, width)
        observation = projected[..., 2, :]
        # Explicit four-token dot products for address and local prediction.
        pair = projected[..., :2, :].flatten(2)
        windows = F.pad(pair, (0, 0, 3, 0)).unfold(1, 4, 1)
        filtered = (windows * layer.conv.weight[:, 0]).sum(-1)
        raw, local = filtered.view(batch, length, heads, 2, width).unbind(-2)
        address = F.normalize(F.silu(raw), dim=-1, eps=1e-6)
        decay, gain = layer.gate(u).chunk(2, -1)
        retention = (7.0 - decay).sigmoid()
        mix = F.linear(u, layer.mix_weight).sigmoid()

        memory = x.new_zeros(batch, heads, width, width)
        last_address = last_local = prediction = x.new_zeros(batch, heads, width)
        messages = []
        for t in range(length):
            residual = observation[:, t] - last_local
            error = observation[:, t] - prediction
            write = torch.einsum("bhi,bhj->bhij", last_address, error)
            memory = retention[:, t, :, None, None] * (
                memory + gain[:, t, :, None, None].sigmoid() * write
            )
            last_address, last_local = address[:, t], local[:, t]
            prediction = last_local + torch.einsum("bhi,bhij->bhj", last_address, memory)
            weight = mix[:, t, :, None]
            messages.append((1 - weight) * residual + weight * prediction)

        z = layer.norm(torch.stack(messages, dim=1)).flatten(-2)
        x = x + layer.out(z * layer.out_gate(u).sigmoid())
        left, right = layer.up(layer.post(x)).chunk(2, -1)
        x = x + layer.down(F.silu(left) * right)
    return F.linear(model.norm(x), model.emb.weight)


class ForecastTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.config = ForecastConfig(
            d_model=16,
            n_heads=2,
            head_dim=8,
            intermediate_size=32,
            n_layers=2,
            vocab_size=41,
        )
        self.model = ForecastLM(self.config, backend="torch")
        self.ids = torch.randint(self.config.vocab_size, (2, 9))
        with torch.no_grad():
            for layer in self.model.layers:
                # Exercise all convolution taps, nonuniform mixing and forgetting.
                layer.conv.weight.normal_(std=0.3)
                layer.mix_weight.normal_(std=0.2)
                layer.gate.bias[: self.config.n_heads].add_(6)

    def test_chunked_logits_and_gradients(self):
        expected = reference_logits(self.model, self.ids)
        state = None
        chunks = []
        for ids in self.ids.split([2, 1, 4, 2], dim=1):
            logits, state = self.model(ids, state)
            chunks.append(logits)
        actual = torch.cat(chunks, dim=1)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

        # A loss on the last token must backpropagate through chunk boundaries.
        params = dict(self.model.named_parameters())
        grads = torch.autograd.grad(actual[:, -1].square().sum(), params.values())
        refs = torch.autograd.grad(expected[:, -1].square().sum(), params.values())
        for name, grad, ref in zip(params, grads, refs):
            with self.subTest(parameter=name):
                torch.testing.assert_close(grad, ref, atol=1e-5, rtol=1e-4)

    @torch.no_grad()
    def test_causal_streaming(self):
        full, state = self.model(self.ids, return_state=False)
        self.assertIsNone(state)
        for t, token in enumerate(self.ids.split(1, dim=1)):
            logits, state = self.model(token, state, last_only=True)
            torch.testing.assert_close(logits, full[:, t : t + 1], atol=1e-5, rtol=1e-4)

    @torch.no_grad()
    def test_prefix_reuse(self):
        prefix, tail = self.ids.split([5, 4], dim=1)
        prefix_logits, state = self.model(prefix)
        for suffix in (tail, tail.flip(1)):
            full, _ = self.model(torch.cat((prefix, suffix), dim=1))
            last, _ = self.model(suffix, state, last_only=True)
            torch.testing.assert_close(prefix_logits, full[:, :5])
            torch.testing.assert_close(last, full[:, -1:])

    @torch.no_grad()
    def test_safetensors_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "latest.pt"
            path = Path(directory) / "weights"
            torch.save(
                {
                    "recipe": {"model": asdict(self.config), "shards": ["local.u16"]},
                    "model": self.model.state_dict(),
                    "optimizer": {"step": 5},
                },
                checkpoint,
            )
            export(checkpoint, path)
            self.assertEqual({p.name for p in path.iterdir()}, {"config.json", "model.safetensors"})
            metadata = json.loads((path / "config.json").read_text(encoding="utf-8"))
            self.assertNotIn("shards", metadata)
            with safe_open(path / "model.safetensors", framework="pt") as weights:
                self.assertEqual(weights.metadata(), {"format": "pt"})
                self.assertEqual(set(weights.keys()), set(self.model.state_dict()))
            loaded = ForecastLM.from_pretrained(
                path,
                backend="torch",
                device="cpu",
                dtype=torch.float32,
            )
        torch.testing.assert_close(loaded.state_dict(), self.model.state_dict())
        torch.testing.assert_close(loaded(self.ids)[0], self.model(self.ids)[0])

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported() and find_spec("fla"),
        "requires a BF16 CUDA device and FLA",
    )
    def test_fused_training(self):
        config = ForecastConfig(
            d_model=2048,
            n_heads=16,
            head_dim=128,
            intermediate_size=4928,
            n_layers=1,
            vocab_size=128,
        )
        model = ForecastLM(config, backend="fla").cuda()
        with torch.no_grad():
            model.layers[0].mix_weight.normal_(std=0.01)
            model.layers[0].conv.weight.add_(0.1 * torch.randn_like(model.layers[0].conv.weight))
        ids = torch.randint(config.vocab_size, (2, 128), device="cuda")
        probe = torch.randn(2, 128, config.vocab_size, device="cuda")

        def run(return_state):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(ids, return_state=return_state)
            grads = torch.autograd.grad((logits * probe).sum(), model.parameters())
            return (logits.detach().float(), *grads)

        for actual, expected in zip(run(False), run(True)):
            error = (actual - expected).norm() / expected.norm().clamp_min(1e-6)
            self.assertLess(error.item(), 0.03)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported() and find_spec("fla"),
        "requires a BF16 CUDA device and FLA",
    )
    @torch.no_grad()
    def test_fla_prefill_and_decode(self):
        config = ForecastConfig(
            d_model=128,
            n_heads=2,
            head_dim=64,
            intermediate_size=256,
            n_layers=1,
            vocab_size=128,
        )
        fast = ForecastLM(config, backend="fla").cuda().bfloat16()
        ref = ForecastLM(config, backend="torch").cuda()
        ref.load_state_dict(fast.state_dict())
        ids = torch.randint(config.vocab_size, (2, 129), device="cuda")
        expected, _ = ref(ids)
        prefix, state = fast(ids[:, :-1].contiguous())
        last, _ = fast(ids[:, -1:].contiguous(), state, last_only=True)
        actual = torch.cat((prefix, last), dim=1).float()
        for segment in (slice(None, -1), slice(-1, None)):
            error = (actual[:, segment] - expected[:, segment]).norm()
            self.assertLess((error / expected[:, segment].norm()).item(), 0.03)


if __name__ == "__main__":
    unittest.main()
