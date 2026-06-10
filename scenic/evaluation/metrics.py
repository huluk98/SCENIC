from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from scenic.architectures.decoder_only.command_eval import canonicalize_command_response


ZERO_WIDTH_PATTERN = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
SPACE_PATTERN = re.compile(r"\s+")
PUNCT_PATTERN = re.compile(r"[\s,，。．.！!？?；;：:\"'`“”‘’、]+")
LEADING_MARKERS = (
    "<|assistant|>",
    "assistant:",
    "Assistant:",
    "ASSISTANT:",
    "回答:",
    "回答：",
    "答案:",
    "答案：",
    "输出:",
    "输出：",
)
STOP_MARKERS = (
    "<|user|>",
    "<|system|>",
    "\nUser:",
    "\n用户:",
    "<|im_start|>user",
    "<|im_start|>system",
)


@dataclass(frozen=True)
class MatchResult:
    normalized_gold: str
    normalized_predictions: list[str]
    em1: bool
    em5: bool


def clean_prediction(text: object, special_tokens: list[str] | None = None) -> str:
    value = unicodedata.normalize("NFKC", str(text))
    value = ZERO_WIDTH_PATTERN.sub("", value)
    for token in special_tokens or []:
        if token:
            value = value.replace(str(token), "")
    for marker in STOP_MARKERS:
        if marker in value:
            value = value.split(marker, 1)[0]
    value = value.strip()
    changed = True
    while changed:
        changed = False
        for marker in LEADING_MARKERS:
            if value.startswith(marker):
                value = value[len(marker) :].strip()
                changed = True
    return value.strip("`'\" \t\r\n")


def normalize_response(text: object, mode: str = "command", special_tokens: list[str] | None = None) -> str:
    value = clean_prediction(text, special_tokens=special_tokens)
    if mode == "raw":
        return value
    value = SPACE_PATTERN.sub("", value)
    if mode == "exact":
        return value
    value = PUNCT_PATTERN.sub("", value)
    if mode == "normalized":
        return value
    if mode == "command":
        return canonicalize_command_response(value)
    raise ValueError(f"Unknown normalization mode {mode!r}; use raw, exact, normalized, or command.")


def match_predictions(gold: object, predictions: list[object], mode: str = "command", special_tokens: list[str] | None = None) -> MatchResult:
    normalized_gold = normalize_response(gold, mode=mode, special_tokens=special_tokens)
    normalized_predictions = [
        normalize_response(prediction, mode=mode, special_tokens=special_tokens)
        for prediction in predictions
    ]
    top1 = normalized_predictions[0] if normalized_predictions else ""
    return MatchResult(
        normalized_gold=normalized_gold,
        normalized_predictions=normalized_predictions,
        em1=bool(normalized_gold and top1 == normalized_gold),
        em5=bool(normalized_gold and normalized_gold in normalized_predictions[:5]),
    )


def aggregate_em(rows: list[dict[str, object]]) -> dict[str, object]:
    scored = [row for row in rows if row.get("normalized_gold")]
    total = len(scored)
    em1 = sum(1 for row in scored if row.get("em1"))
    em5 = sum(1 for row in scored if row.get("em5"))
    return {
        "rows": len(rows),
        "scored_rows": total,
        "em1_correct": em1,
        "em5_correct": em5,
        "em1": em1 / total if total else None,
        "em5": em5 / total if total else None,
    }
