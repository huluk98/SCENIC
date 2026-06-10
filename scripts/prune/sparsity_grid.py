#!/usr/bin/env python
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import shlex


LEVELS = (0.0, 0.3, 0.5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print SCENIC dense/pruning commands for the 0%, 30%, and 50% sparsity grid.")
    parser.add_argument("--architecture", choices=("encoder_decoder", "decoder_only", "encoder_only"), required=True)
    parser.add_argument("--model", "--checkpoint", dest="model", required=True)
    parser.add_argument("--method", default="magnitude")
    parser.add_argument("--output-root", default="outputs/pruning")
    return parser.parse_args()


def command_for(args: argparse.Namespace, sparsity: float) -> str:
    arch = args.architecture
    model = shlex.quote(args.model)
    output_root = shlex.quote(args.output_root)
    if sparsity == 0.0:
        script = {
            "encoder_decoder": "scripts/evaluate/encoder_decoder.py",
            "decoder_only": "scripts/evaluate/decoder_only.py",
            "encoder_only": "scripts/evaluate/encoder_only.py",
        }[arch]
        flag = "--checkpoint" if arch == "encoder_only" else "--model-path"
        return f"python {script} {flag} {model} --dataset benchmark --limit 5 --output-dir {output_root}/{arch}/dense"
    if arch == "encoder_decoder":
        return (
            f"python scripts/prune/encoder_decoder.py --model {model} --method {shlex.quote(args.method)} "
            f"--sparsity {sparsity} --max-train-examples 5 --max-benchmark-examples 5 "
            f"--output-json {output_root}/{arch}/{args.method}_{int(sparsity * 100)}.json --dry-run"
        )
    if arch == "decoder_only":
        return (
            f"python scripts/prune/decoder_only.py --checkpoint {model} --method {shlex.quote(args.method)} "
            f"--sparsity {sparsity} --output-dir {output_root}/{arch}/{args.method}_{int(sparsity * 100)}"
        )
    return (
        f"python scripts/prune/encoder_only.py --checkpoint {model} --sparsity {sparsity} "
        f"--output {output_root}/{arch}/magnitude_{int(sparsity * 100)}"
    )


def main() -> None:
    args = parse_args()
    for sparsity in LEVELS:
        print(command_for(args, sparsity))


if __name__ == "__main__":
    main()
