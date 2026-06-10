from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from scenic.evaluation.io import get_prompt, get_response, read_records, resolve_dataset, write_csv, write_json, write_jsonl
from scenic.evaluation.metrics import aggregate_em, match_predictions
from scenic.utils.paths import resolve_repo_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standard EM@1/EM@5 response-selection evaluation for the encoder-only track.")
    parser.add_argument("--checkpoint", required=True, help="SCENIC encoder-only SFT checkpoint directory.")
    parser.add_argument("--dataset", default="benchmark", choices=("training", "contrastive", "benchmark"))
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--output-dir", default="outputs/evaluation/encoder_only")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-input-length", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--normalization", default="command", choices=("raw", "exact", "normalized", "command"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto", choices=("auto", "fp32", "fp16", "bf16"))
    return parser.parse_args()


def select_device(name: str):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(name: str, device: Any):
    import torch

    if name == "auto":
        return torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    if name == "fp32":
        return torch.float32
    if name == "fp16":
        return torch.float16 if device.type == "cuda" else torch.float32
    if name == "bf16":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    raise ValueError(f"Unknown dtype {name!r}")


def batched(rows: list[dict[str, Any]], batch_size: int):
    for start in range(0, len(rows), max(1, int(batch_size))):
        yield start, rows[start : start + max(1, int(batch_size))]


def main() -> None:
    import torch

    from scenic.architectures.encoder_only.scenic_sft import ensure_token_type_ids, load_scenic_checkpoint

    args = parse_args()
    data_file = resolve_dataset(args.dataset, args.data_path)
    records = read_records(data_file)
    if args.limit is not None:
        records = records[: int(args.limit)]

    device = select_device(args.device)
    model, tokenizer, label2response = load_scenic_checkpoint(Path(args.checkpoint).expanduser(), device=device)
    eval_dtype = resolve_dtype(args.dtype, device)
    model.to(device=device, dtype=eval_dtype)
    model.eval()

    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for start, batch in batched(records, args.batch_size):
            prompts = [get_prompt(record) for record in batch]
            golds = [get_response(record) for record in batch]
            encoded = tokenizer(
                prompts,
                padding=True,
                truncation=True,
                max_length=int(args.max_input_length),
                return_tensors="pt",
            )
            encoded = ensure_token_type_ids(dict(encoded))
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(encoded)["logits"]
            top_probs, top_indices = torch.topk(torch.softmax(logits, dim=-1), k=min(5, logits.shape[-1]), dim=-1)
            top_probs_list = top_probs.detach().cpu().tolist()
            top_indices_list = top_indices.detach().cpu().tolist()
            for offset, record in enumerate(batch):
                predictions = [label2response[int(label_id)] for label_id in top_indices_list[offset]]
                match = match_predictions(golds[offset], predictions, mode=args.normalization)
                rows.append(
                    {
                        "index": start + offset,
                        "id": record.get("id", start + offset),
                        "difficulty": record.get("difficulty", ""),
                        "task_type": record.get("task_type", ""),
                        "source": record.get("source", ""),
                        "prompt": prompts[offset],
                        "gold_response": golds[offset],
                        "prediction": predictions[0] if predictions else "",
                        "predictions": predictions,
                        "top5": [
                            {"response": response, "score": float(score)}
                            for response, score in zip(predictions, top_probs_list[offset])
                        ],
                        "normalized_gold": match.normalized_gold,
                        "normalized_prediction": match.normalized_predictions[0] if match.normalized_predictions else "",
                        "normalized_predictions": match.normalized_predictions,
                        "em1": match.em1,
                        "em5": match.em5,
                    }
                )

    output_dir = resolve_repo_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "architecture": "encoder_only",
        "checkpoint": str(args.checkpoint),
        "dataset": args.dataset,
        "data_path": str(data_file),
        "output_dir": str(output_dir),
        "normalization": args.normalization,
        "max_input_length": int(args.max_input_length),
        **aggregate_em(rows),
    }
    write_jsonl(output_dir / "predictions.jsonl", rows)
    write_csv(output_dir / "predictions.csv", rows)
    write_json(output_dir / "summary.json", summary)
    print(f"wrote predictions: {output_dir / 'predictions.jsonl'}")
    print(f"wrote summary: {output_dir / 'summary.json'}")
    if summary["em1"] is not None:
        print(f"EM@1: {summary['em1']:.6f} ({summary['em1_correct']}/{summary['scored_rows']})")
        print(f"EM@5: {summary['em5']:.6f} ({summary['em5_correct']}/{summary['scored_rows']})")


if __name__ == "__main__":
    main()
