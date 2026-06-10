from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scenic.evaluation.io import get_prompt, get_response, read_records, resolve_dataset, write_csv, write_json, write_jsonl
from scenic.evaluation.metrics import aggregate_em, match_predictions
from scenic.utils.paths import resolve_repo_path


@dataclass
class GenerativeEvalConfig:
    architecture: str
    model_path: str
    dataset: str = "benchmark"
    data_path: str | None = None
    output_dir: str = "outputs/evaluation"
    limit: int | None = None
    max_input_length: int = 64
    max_new_tokens: int = 32
    batch_size: int = 4
    num_beams: int = 5
    num_return_sequences: int = 5
    prompt_format: str = "auto"
    system_prompt: str = ""
    normalization: str = "command"
    device: str = "auto"
    dtype: str = "auto"
    trust_remote_code: bool = True
    local_files_only: bool = False


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--model-path", required=True, help="Hugging Face model id or local checkpoint path.")
    parser.add_argument("--dataset", default="benchmark", choices=("training", "contrastive", "benchmark"))
    parser.add_argument("--data-path", default=None, help="Override --dataset with an explicit JSON file.")
    parser.add_argument("--output-dir", default="outputs/evaluation")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-input-length", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--num-return-sequences", type=int, default=5)
    parser.add_argument("--prompt-format", default="auto", choices=("auto", "raw", "legacy", "qwen-instruct"))
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--normalization", default="command", choices=("raw", "exact", "normalized", "command"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto", choices=("auto", "fp32", "fp16", "bf16"))
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=False)
    return parser


def select_device(name: str):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def dtype_kwargs(name: str, device: Any) -> dict[str, Any]:
    import torch

    if name == "auto":
        return {}
    if name == "fp32":
        return {"torch_dtype": torch.float32}
    if name == "fp16":
        return {"torch_dtype": torch.float16 if device.type == "cuda" else torch.float32}
    if name == "bf16":
        return {"torch_dtype": torch.bfloat16 if device.type == "cuda" else torch.float32}
    raise ValueError(f"Unknown dtype {name!r}")


def special_tokens(tokenizer: Any) -> list[str]:
    values = [
        "<|eos|>",
        "<|im_end|>",
        getattr(tokenizer, "bos_token", None),
        getattr(tokenizer, "eos_token", None),
        getattr(tokenizer, "pad_token", None),
        getattr(tokenizer, "unk_token", None),
    ]
    return [str(value) for value in values if value]


def configure_tokenizer(tokenizer: Any, architecture: str) -> None:
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None):
        tokenizer.pad_token = tokenizer.eos_token
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
    if architecture == "decoder_only":
        tokenizer.padding_side = "left"


def resolve_prompt_format(requested: str, architecture: str, model_path: str, tokenizer: Any) -> str:
    if requested != "auto":
        return requested
    if architecture == "decoder_only":
        lower = str(model_path).lower()
        if getattr(tokenizer, "chat_template", None) and "instruct" in lower:
            return "qwen-instruct"
        return "legacy"
    return "raw"


def format_prompt(prompt: str, tokenizer: Any, prompt_format: str, system_prompt: str) -> str:
    if prompt_format == "raw":
        return prompt
    if prompt_format == "legacy":
        return f"<|user|>\n{prompt}\n<|assistant|>\n"
    if prompt_format == "qwen-instruct":
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    raise ValueError(f"Unknown prompt format {prompt_format!r}")


def batched(rows: list[dict[str, Any]], batch_size: int):
    for start in range(0, len(rows), max(1, int(batch_size))):
        yield start, rows[start : start + max(1, int(batch_size))]


def run_generative_eval(config: GenerativeEvalConfig) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

    if config.num_return_sequences > config.num_beams:
        raise ValueError("--num-return-sequences cannot exceed --num-beams.")
    data_file = resolve_dataset(config.dataset, config.data_path)
    records = read_records(data_file)
    if config.limit is not None:
        records = records[: int(config.limit)]

    device = select_device(config.device)
    model_path = str(Path(config.model_path).expanduser())
    load_kwargs = {
        "trust_remote_code": config.trust_remote_code,
        "local_files_only": config.local_files_only,
        **dtype_kwargs(config.dtype, device),
    }
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=config.trust_remote_code, local_files_only=config.local_files_only)
    configure_tokenizer(tokenizer, config.architecture)
    model_cls = AutoModelForCausalLM if config.architecture == "decoder_only" else AutoModelForSeq2SeqLM
    model = model_cls.from_pretrained(model_path, **load_kwargs)
    if len(tokenizer) > int(model.get_input_embeddings().weight.shape[0]):
        model.resize_token_embeddings(len(tokenizer))
    model.to(device)
    model.eval()

    prompt_format = resolve_prompt_format(config.prompt_format, config.architecture, model_path, tokenizer)
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for start, batch in batched(records, config.batch_size):
            prompts = [get_prompt(record) for record in batch]
            golds = [get_response(record) for record in batch]
            formatted_prompts = [
                format_prompt(prompt, tokenizer=tokenizer, prompt_format=prompt_format, system_prompt=config.system_prompt)
                for prompt in prompts
            ]
            encoded = tokenizer(
                formatted_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=int(config.max_input_length),
                add_special_tokens=prompt_format == "raw",
            )
            encoded = {key: value.to(device) for key, value in encoded.items() if key != "token_type_ids"}
            prompt_width = int(encoded["input_ids"].shape[-1])
            output_ids = model.generate(
                **encoded,
                max_new_tokens=int(config.max_new_tokens),
                do_sample=False,
                num_beams=int(config.num_beams),
                num_return_sequences=int(config.num_return_sequences),
                pad_token_id=getattr(tokenizer, "pad_token_id", None),
                eos_token_id=getattr(tokenizer, "eos_token_id", None),
            )
            decoded: list[str] = []
            for output_row in output_ids:
                completion_ids = output_row[prompt_width:] if config.architecture == "decoder_only" else output_row
                decoded.append(tokenizer.decode(completion_ids, skip_special_tokens=False))
            group_size = int(config.num_return_sequences)
            for offset, record in enumerate(batch):
                predictions = decoded[offset * group_size : (offset + 1) * group_size]
                match = match_predictions(
                    golds[offset],
                    predictions,
                    mode=config.normalization,
                    special_tokens=special_tokens(tokenizer),
                )
                row = {
                    "index": start + offset,
                    "id": record.get("id", start + offset),
                    "difficulty": record.get("difficulty", ""),
                    "task_type": record.get("task_type", ""),
                    "source": record.get("source", ""),
                    "prompt": prompts[offset],
                    "formatted_prompt": formatted_prompts[offset],
                    "gold_response": golds[offset],
                    "prediction": predictions[0] if predictions else "",
                    "predictions": predictions,
                    "normalized_gold": match.normalized_gold,
                    "normalized_prediction": match.normalized_predictions[0] if match.normalized_predictions else "",
                    "normalized_predictions": match.normalized_predictions,
                    "em1": match.em1,
                    "em5": match.em5,
                }
                rows.append(row)

    output_dir = resolve_repo_path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "architecture": config.architecture,
        "model_path": config.model_path,
        "dataset": config.dataset,
        "data_path": str(data_file),
        "output_dir": str(output_dir),
        "prompt_format": prompt_format,
        "normalization": config.normalization,
        "generation": {
            "max_input_length": config.max_input_length,
            "max_new_tokens": config.max_new_tokens,
            "num_beams": config.num_beams,
            "num_return_sequences": config.num_return_sequences,
        },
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
    return summary
