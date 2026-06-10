from __future__ import annotations

import argparse

from scenic.evaluation.generative import GenerativeEvalConfig, add_common_args, run_generative_eval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standard EM@1/EM@5 evaluation for the decoder-only track.")
    add_common_args(parser)
    parser.set_defaults(output_dir="outputs/evaluation/decoder_only", prompt_format="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_generative_eval(GenerativeEvalConfig(architecture="decoder_only", **vars(args)))


if __name__ == "__main__":
    main()
