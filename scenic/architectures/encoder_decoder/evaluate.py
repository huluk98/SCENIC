from __future__ import annotations

import argparse

from scenic.evaluation.generative import GenerativeEvalConfig, add_common_args, run_generative_eval


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standard EM@1/EM@5 evaluation for the encoder-decoder track.")
    add_common_args(parser)
    parser.set_defaults(output_dir="outputs/evaluation/encoder_decoder", prompt_format="raw")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_generative_eval(GenerativeEvalConfig(architecture="encoder_decoder", **vars(args)))


if __name__ == "__main__":
    main()
