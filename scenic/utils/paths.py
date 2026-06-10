from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (repo_root() / path).resolve()


def dataset_path(name: str) -> Path:
    mapping = {
        "training": "examples/data/SCENIC_full_training_dataset.json",
        "contrastive": "examples/data/SCENIC_full_anchor_positive_negative.json",
        "benchmark": "examples/data/iot_instruction_benchmark_200.json",
    }
    try:
        return resolve_repo_path(mapping[name])
    except KeyError as exc:
        raise ValueError(f"Unknown dataset name {name!r}; use training, contrastive, or benchmark.") from exc
