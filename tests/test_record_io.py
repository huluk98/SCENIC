import json

from scenic.evaluation.io import get_prompt, get_response, read_records


def test_read_records_supports_wrapped_records(tmp_path) -> None:
    path = tmp_path / "records.json"
    path.write_text(json.dumps({"records": [{"prompt": "p", "response": "r"}]}), encoding="utf-8")
    rows = read_records(path)
    assert get_prompt(rows[0]) == "p"
    assert get_response(rows[0]) == "r"
