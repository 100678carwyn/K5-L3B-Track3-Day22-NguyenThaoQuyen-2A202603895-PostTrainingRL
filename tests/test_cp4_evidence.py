import pytest

from evaluate import build_score, reject_mock
from rlvr.evidence import load_manifest, read_jsonl, require_manifest_files, validate_coverage


@pytest.fixture
def inputs():
    return [read_jsonl(f"tests/fixtures/mock/{name}.jsonl") for name in ("heldout", "heldout_tasks")]


def test_missing_rows_rejected(inputs):
    rows, tasks = inputs
    with pytest.raises(ValueError, match="Thiếu mẫu"):
        validate_coverage(rows[:-1], tasks, "mock")


def test_duplicate_rows_rejected(inputs):
    rows, tasks = inputs
    with pytest.raises(ValueError, match="bị trùng"):
        validate_coverage(rows + rows[:1], tasks, "mock")


def test_source_label_required(inputs):
    rows, tasks = inputs
    rows[0].pop("source")
    with pytest.raises(ValueError, match="nhãn nguồn"):
        validate_coverage(rows, tasks, "mock")


def test_mock_never_graded():
    with pytest.raises(ValueError, match="mock"):
        reject_mock({"source": "mock"})


def test_missing_recorded_is_actionable(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="Chưa có bản ghi recorded.*--source own"):
        load_manifest("recorded")


def test_raw_files_must_be_in_manifest():
    with pytest.raises(ValueError, match="thiếu SHA-256 của heldout.jsonl"):
        require_manifest_files({"files": {"dev.jsonl": "digest"}}, "heldout.jsonl")


def test_score_public_schema():
    score = build_score("0" * 40, [], [])
    assert list(sorted(score)) == [
        "checks", "commit", "d_max", "d_points", "lab", "llm_mode", "mode", "rule_violations", "version"
    ], "Giữ schema điểm công khai."
    assert score["d_max"] == 81 and score["mode"] == "public", "Điểm D tối đa là 81."
