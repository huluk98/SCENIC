from scenic.evaluation.metrics import aggregate_em, match_predictions, normalize_response


def test_command_normalization_collapses_polite_prefixes() -> None:
    assert normalize_response("好的，打开客厅灯") == normalize_response("打开 客厅 灯")


def test_match_predictions_reports_em1_and_em5() -> None:
    result = match_predictions("打开空调", ["关闭空调", "打开空调"], mode="command")
    assert not result.em1
    assert result.em5


def test_aggregate_em_handles_empty_scored_rows() -> None:
    summary = aggregate_em([{"normalized_gold": "", "em1": False, "em5": False}])
    assert summary["rows"] == 1
    assert summary["scored_rows"] == 0
    assert summary["em1"] is None
    assert summary["em5"] is None
