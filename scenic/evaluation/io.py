from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from scenic.utils.paths import dataset_path, resolve_repo_path


PROMPT_FIELDS = ("prompt", "anchor", "instruction", "question", "input", "text", "query")
RESPONSE_FIELDS = ("response", "output", "answer", "completion", "target")


def read_records(path: str | Path) -> list[dict[str, Any]]:
    data_path = resolve_repo_path(path)
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        records = None
        for key in ("data", "records", "items", "examples", "train", "test", "validation"):
            value = payload.get(key)
            if isinstance(value, list):
                records = value
                break
        if records is None:
            records = [payload]
    else:
        raise ValueError(f"{data_path} must contain a JSON list or object.")
    clean: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{data_path}:{index} must be a JSON object.")
        clean.append(record)
    return clean


def resolve_dataset(dataset: str | None, data_path: str | Path | None) -> Path:
    if data_path:
        return resolve_repo_path(data_path)
    return dataset_path(dataset or "benchmark")


def get_prompt(record: dict[str, Any]) -> str:
    for field in PROMPT_FIELDS:
        value = str(record.get(field, "")).strip()
        if value:
            return value
    raise KeyError(f"Could not find prompt field in keys: {sorted(record)}")


def get_response(record: dict[str, Any]) -> str:
    for field in RESPONSE_FIELDS:
        value = str(record.get(field, "")).strip()
        if value:
            return value
    return ""


def write_json(path: str | Path, payload: Any) -> None:
    output_path = resolve_repo_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output_path = resolve_repo_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output_path = resolve_repo_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "index",
        "id",
        "difficulty",
        "task_type",
        "prompt",
        "gold_response",
        "prediction",
        "normalized_gold",
        "normalized_prediction",
        "em1",
        "em5",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
