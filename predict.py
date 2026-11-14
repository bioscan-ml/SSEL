"""Predict taxonomic labels and report DNA cone checks for a FASTA file."""

import argparse
import json
from pathlib import Path

import torch

from ssel.model import SSELInference


def read_fasta(path):
    """Yield (header, sequence) for each nonempty FASTA record."""
    name = None
    pieces = []
    with path.open(encoding="utf-8") as source:
        for line_number, raw_line in enumerate(source, 1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    if not pieces:
                        raise ValueError(f"Empty sequence for {name!r}")
                    yield name, "".join(pieces)
                name = line[1:].strip()
                if not name:
                    raise ValueError(f"Empty FASTA header on line {line_number}")
                pieces = []
            else:
                if name is None:
                    raise ValueError(f"Expected a FASTA header before line {line_number}")
                pieces.append("".join(line.split()))
    if name is None:
        raise ValueError("The FASTA file has no records")
    if not pieces:
        raise ValueError(f"Empty sequence for {name!r}")
    yield name, "".join(pieces)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Directory containing Ver_1_0")
    parser.add_argument("--model", default="ssel", help="Checkpoint alias from artifacts.json")
    parser.add_argument("--fasta", type=Path, required=True, help="FASTA with uppercase DNA barcodes")
    parser.add_argument("--device", default="cpu", help="PyTorch device, such as cpu or cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        records = list(read_fasta(args.fasta))
        model = SSELInference.from_bundle(args.bundle, args.model, args.device)
        predictions = []
        for start in range(0, len(records), args.batch_size):
            batch = records[start : start + args.batch_size]
            scores = model.predict([sequence for _, sequence in batch])
            predictions.extend(
                {"id": name, **result} for (name, _), result in zip(batch, scores)
            )
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")
    print(json.dumps({"model": args.model, "predictions": predictions}, indent=2, ensure_ascii=False))



if __name__ == "__main__":
    main()
