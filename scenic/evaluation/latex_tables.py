from __future__ import annotations

import argparse
import csv
from pathlib import Path

from scenic.utils.paths import resolve_repo_path


def percent(value: str) -> str:
    if value in ("", "None", None):
        return "--"
    try:
        return f"{float(value) * 100:.2f}"
    except (TypeError, ValueError):
        return "--"


def escape_latex(value: object) -> str:
    text = "" if value is None else str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def render_table(rows: list[dict[str, str]], caption: str, label: str) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\begin{tabular}{llllrr}",
        r"\hline",
        r"Architecture & Dataset & Normalization & Rows & EM@1 & EM@5 \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    escape_latex(row.get("architecture", "")),
                    escape_latex(row.get("dataset", "")),
                    escape_latex(row.get("normalization", "")),
                    escape_latex(row.get("scored_rows", "")),
                    percent(row.get("em1", "")),
                    percent(row.get("em5", "")),
                ]
            )
            + r" \\"
        )
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            rf"\caption{{{escape_latex(caption)}}}",
            rf"\label{{{escape_latex(label)}}}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a LaTeX table from SCENIC evaluation_summary.csv.")
    parser.add_argument("--csv", default="outputs/tables/evaluation_summary.csv")
    parser.add_argument("--output", default="outputs/tables/evaluation_summary.tex")
    parser.add_argument("--caption", default="SCENIC normalized exact-match evaluation.")
    parser.add_argument("--label", default="tab:scenic_em")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_rows(resolve_repo_path(args.csv))
    output = resolve_repo_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_table(rows, args.caption, args.label), encoding="utf-8")
    print(f"wrote LaTeX table: {output}")


if __name__ == "__main__":
    main()
