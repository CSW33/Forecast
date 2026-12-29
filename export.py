"""Extract inference weights from a local Forecast training checkpoint."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import save_file

from forecast import ForecastConfig, ForecastLM


def export(checkpoint, output):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    config = ForecastConfig(**data["recipe"]["model"])
    with torch.device("meta"):
        model = ForecastLM(config)
    model.load_state_dict(data["model"], strict=True, assign=True)
    weights = model.state_dict()
    if any(t.dtype != torch.float32 for t in weights.values()):
        raise ValueError("Expected FP32 training parameters")
    metadata = {
        "model_type": "forecast",
        "architectures": ["ForecastLM"],
        **asdict(config),
        "tie_word_embeddings": True,
        "eos_token_id": 2,
        "torch_dtype": "float32",
    }
    output.mkdir(parents=True)
    save_file(weights, output / "model.safetensors", metadata={"format": "pt"})
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New directory for inference")
    args = parser.parse_args()
    export(args.checkpoint, args.output)
