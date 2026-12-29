# Forecast

**Today's query is tomorrow's key.** Forecast is a recurrent language model that uses a prediction error to update a fixed-size memory. This repository contains the model, generation code, pretraining recipe, and fused Triton kernels.

[Model weights](https://huggingface.co/CSW33/Forecast-1.3B-100BFineWeb) · [Model implementation](forecast/model.py) · [Training kernels](forecast/fused.py)

## Quick start

Use Python 3.10 or newer. For a GPU installation, install a CUDA build of PyTorch first.

```bash
git clone https://github.com/CSW33/Forecast.git
cd Forecast
python -m pip install -e . huggingface_hub
hf download CSW33/Forecast-1.3B-100BFineWeb --local-dir weights
python generate.py --model weights --tokenizer /path/to/tokenizer.json \
    --prompt "The capital of France is" --max-new-tokens 16
```

The default command runs the PyTorch reference recurrence on CPU in FP32. On Linux with a BF16-capable CUDA GPU, install `python -m pip install -e '.[cuda]'` and append `--backend fla` to the generation command. Both paths use greedy decoding. Set `--chunk-size` to bound the prompt length processed in each call.

The model uses the 32,000-token Llama 2 vocabulary. Supply your own authorized copy of `tokenizer.json`. The file used for training has SHA-256 `fc4f0bd70b3709312d9d1d9e5ba674794b6bc5abc17429897a540f93882f25fc`. Text prompts are encoded without adding a beginning-of-sequence token.

## How Forecast updates memory

Each head predicts the next latent observation by adding a local prediction to a memory read. One step later, it writes the error at the address used for that read. With a unit query $q_t$, local prediction $m_t$, observation $y_t$, write gain $\beta_t$, and retention $\rho_t$, the recurrence is

$$
\begin{aligned}
e_t &= y_t - m_{t-1} - S_{t-1}^{\top} q_{t-1}, \\
S_t &= \rho_t \left(S_{t-1} + \beta_t q_{t-1} e_t^{\top}\right), \\
p_t &= m_t + S_t^{\top} q_t.
\end{aligned}
$$

The initial matrix, previous query, and previous local prediction are zero. A four-tap causal depthwise convolution forms the query and local prediction features. The observation is projected directly from the current input. Each head mixes the new prediction with the local residual before the output projection.

The [reference implementation](forecast/model.py) evaluates the recurrence directly. The accelerated path uses a single [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention) gated delta scan per layer. Its key is the delayed query and its value is the local residual scaled by retention.

## Streaming inference

The returned state contains the memory matrix, previous query, previous local prediction, and convolution cache of each layer. Keep the batch order fixed across calls. Start an independent sequence with `state=None`.

```python
import torch
from forecast import ForecastLM
from forecast.tokenization import load_tokenizer

model = ForecastLM.from_pretrained("weights")
tokenizer = load_tokenizer("/path/to/tokenizer.json")
ids = torch.tensor([tokenizer.encode("The capital of France is", add_special_tokens=False).ids])

with torch.inference_mode():
    logits, state = model(ids, last_only=True)
    next_id = logits.argmax(dim=-1)
    logits, state = model(next_id, state, last_only=True)
```

For CUDA, pass `backend="fla", device="cuda", dtype=torch.bfloat16` to `from_pretrained` and place the input IDs on the same device. The loader reads only `config.json` and `model.safetensors` from a local directory.

## Pretraining

The released model has 24 layers, 16 heads of width 128, and an FFN width of 4,928. Its input embeddings and output projection share weights. It was trained on 100 billion tokens from the English [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 100BT sample.

Point `--source` at the directory containing the sample's Parquet files. Choose a fresh output directory. The packer reads the files in lexical order, skips blank documents, and appends EOS ID 2 to each document. You can also supply prepacked little-endian uint16 shards named `*.u16`.

```bash
python -m pip install -e '.[cuda,data]'
python prepare.py --source /path/to/sample/100BT --tokenizer /path/to/tokenizer.json --output data
torchrun --standalone --nproc-per-node=8 train.py --data data --output checkpoints
```

The default recipe uses 4,096-token sequences, 524,288 target tokens per optimizer update, and BF16 autocast with FP32 parameters. Each sequence starts from an empty memory. The learning rate warms up to 0.0004 over the first billion tokens, then follows a cosine schedule to 0.00004. The trainer uses one pass through the shuffled sequence blocks and checks that enough complete sequences are available.

Use `--batch-size` to change the per-device microbatch. Gradient accumulation preserves the global token budget. Use `--stop-step` for a short run with the same schedule and `--resume` to continue from `latest.pt` in the output directory. This local training checkpoint includes optimizer state.

For the 1.3B configuration, the FLA training path fuses the packed causal convolution, scan input preparation, gated readout with RMS normalization, and SwiGLU. It also uses activation checkpointing, fused linear cross-entropy, and fused AdamW. Streaming inference preserves the recurrent caches across chunks.

To run inference on your own training checkpoint, export its parameters and model configuration into a new directory.

```bash
python export.py checkpoints/latest.pt --output weights
```

## Tests

```bash
python -m unittest discover -s tests -v
python train.py --smoke-test
```

The tests cover the explicit error recurrence, gradients across chunk boundaries, causal decoding, prefix reuse, and checkpoint loading. A BF16 CUDA device with FLA enables the additional inference and fused training comparisons. The smoke test runs two CPU updates on a small model and synthetic data.

## License

The Forecast source code and documentation are released under the [MIT License](LICENSE). The [Forecast 1.3B weights](https://huggingface.co/CSW33/Forecast-1.3B-100BFineWeb) are also licensed under MIT. Third-party dependencies, datasets, and the separately obtained tokenizer remain subject to their respective terms.
