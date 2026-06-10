from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from scenic.utils.paths import resolve_repo_path


def read_summary(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return payload


def flatten_summary(path: Path, summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "source": str(path),
        "architecture": summary.get("architecture", ""),
        "model_path": summary.get("model_path") or summary.get("checkpoint") or "",
        "dataset": summary.get("dataset", ""),
        "data_path": summary.get("data_path", ""),
        "normalization": summary.get("normalization", ""),
        "rows": summary.get("rows", ""),
        "scored_rows": summary.get("scored_rows", ""),
        "em1_correct": summary.get("em1_correct", ""),
        "em5_correct": summary.get("em5_correct", ""),
        "em1": summary.get("em1", ""),
        "em5": summary.get("em5", ""),
    }


def find_summaries(inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for value in inputs:
        path = resolve_repo_path(value)
        if path.is_dir():
            paths.extend(sorted(path.rglob("summary.json")))
        else:
            paths.append(path)
    return paths


def write_json(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source",
        "architecture",
        "model_path",
        "dataset",
        "data_path",
        "normalization",
        "rows",
        "scored_rows",
        "em1_correct",
        "em5_correct",
        "em1",
        "em5",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate SCENIC evaluation summary.json files.")
    parser.add_argument("inputs", nargs="+", help="summary.json files or directories containing summary.json files.")
    parser.add_argument("--json-output", default="outputs/tables/evaluation_summary.json")
    parser.add_argument("--csv-output", default="outputs/tables/evaluation_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [flatten_summary(path, read_summary(path)) for path in find_summaries(args.inputs)]
    json_output = resolve_repo_path(args.json_output)
    csv_output = resolve_repo_path(args.csv_output)
    write_json(json_output, rows)
    write_csv(csv_output, rows)
    print(f"wrote JSON: {json_output}")
    print(f"wrote CSV: {csv_output}")


if __name__ == "__main__":
    main()
