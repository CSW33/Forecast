"""Pack one FineWeb-Edu Parquet sample into a stream of little-endian uint16 IDs."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, type=Path, help="Single directory of *.parquet files"
    )
    parser.add_argument("--tokenizer", required=True, type=Path, help="Llama 2 tokenizer.json")
    parser.add_argument("--output", required=True, type=Path, help="New directory for *.u16 shards")
    args = parser.parse_args()

    import numpy as np
    import pyarrow.parquet as pq

    from forecast.tokenization import load_tokenizer

    files = sorted(args.source.glob("*.parquet"))
    if not files:
        parser.error("No *.parquet files directly inside --source")
    tok = load_tokenizer(args.tokenizer)

    # Publish the directory only after the full stream is ready.
    if args.output.exists():
        raise FileExistsError(args.output)
    staging = args.output.with_name(args.output.name + ".packing")
    staging.mkdir(parents=True)
    total = 0
    for i, path in enumerate(files):
        with pq.ParquetFile(path) as src, (staging / f"{i:06d}.u16").open("wb") as dst:
            if "text" not in src.schema_arrow.names:
                raise ValueError(f"Missing text column in {path}")
            for batch in src.iter_batches(batch_size=64, columns=["text"]):
                texts = [s for s in batch.column(0).to_pylist() if s and s.strip()]
                if not texts:
                    continue
                ids = []
                for doc in tok.encode_batch(texts, add_special_tokens=False):
                    ids.extend(doc.ids)
                    ids.append(2)
                np.asarray(ids, dtype="<u2").tofile(dst)
                total += len(ids)
        print(f"Packed {i + 1}/{len(files)} files, {total:,} tokens", flush=True)
    if total < 2:
        raise ValueError("No nonempty documents")
    staging.rename(args.output)


if __name__ == "__main__":
    main()
