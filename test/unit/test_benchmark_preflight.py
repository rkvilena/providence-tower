"""Unit tests for the golden-dataset expected-ID preflight."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from test import benchmark_preflight as pf
from test import benchmark_runner


class FakeStore:
    def __init__(self, present: set[str]) -> None:
        self.present = present
        self.calls: list[list[str]] = []

    def existing_ids(self, ids):
        self.calls.append(list(ids))
        return set(ids) & self.present


def write_dataset(path, records) -> None:
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )


def test_find_missing_returns_only_affected_questions_in_order():
    rows = [
        {"id": 1, "context_chunk": "a, b"},
        {"id": 2, "context_chunk": "c"},
        {"id": 3, "context_chunk": "a, d, e"},
    ]
    store = FakeStore({"a", "c", "e"})

    missing = pf.find_missing(rows, store)

    assert missing == {1: ["b"], 3: ["d"]}
    assert store.calls == [["a", "b", "c", "d", "e"]]


def test_find_missing_returns_empty_when_all_present():
    rows = [{"id": 1, "context_chunk": "a, b"}]
    store = FakeStore({"a", "b"})

    assert pf.find_missing(rows, store) == {}


def test_find_missing_empty_dataset_skips_store():
    store = FakeStore(set())

    assert pf.find_missing([], store) == {}
    assert store.calls == []


def test_cli_exits_nonzero_and_lists_missing_ids(tmp_path, capsys):
    dataset = tmp_path / "dataset.jsonl"
    write_dataset(
        dataset,
        [
            {"id": 10, "context_chunk": "a, missing-1"},
            {"id": 11, "context_chunk": "present"},
        ],
    )
    store = FakeStore({"a", "present"})

    with patch("core.vector_store_factory.create_vector_store", return_value=store):
        exit_code = pf.main(["--dataset", str(dataset)])

    output = capsys.readouterr().out
    assert exit_code == 1
    assert "#10" in output
    assert "missing-1" in output
    assert "#11" not in output


def test_cli_exits_zero_when_all_present(tmp_path, capsys):
    dataset = tmp_path / "dataset.jsonl"
    write_dataset(dataset, [{"id": 1, "context_chunk": "a, b"}])
    store = FakeStore({"a", "b"})

    with patch("core.vector_store_factory.create_vector_store", return_value=store):
        exit_code = pf.main(["--dataset", str(dataset)])

    assert exit_code == 0
    assert "preflight OK" in capsys.readouterr().out


def test_runner_aborts_before_any_question_when_expected_ids_missing(
    tmp_path, monkeypatch, capsys
):
    dataset = tmp_path / "dataset.jsonl"
    write_dataset(
        dataset,
        [
            {
                "id": 10,
                "question": "What is missing?",
                "context_chunk": "present, missing-1",
                "ground_truth": "n/a",
            }
        ],
    )
    monkeypatch.setattr(benchmark_runner, "GOLDEN_DATASET", dataset)
    store = FakeStore({"present"})

    class ExplodingService:
        def __init__(self, *args, **kwargs):
            raise AssertionError("service constructed before preflight")

    with (
        patch.object(benchmark_runner, "create_vector_store", return_value=store),
        patch.object(benchmark_runner, "RagService", ExplodingService),
        patch.object(
            benchmark_runner,
            "run_question",
            side_effect=AssertionError("question executed"),
        ),
    ):
        exit_code = benchmark_runner.main(["--ids", "10", "--run-id", "gate-test"])

    output = capsys.readouterr().out
    assert exit_code == 1
    assert "What is missing?" in output
    assert "missing-1" in output


def test_runner_preflight_checks_only_selected_rows(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset.jsonl"
    write_dataset(
        dataset,
        [
            {
                "id": 1,
                "question": "Present?",
                "context_chunk": "present",
                "ground_truth": "n/a",
            },
            {
                "id": 2,
                "question": "Missing?",
                "context_chunk": "missing-1",
                "ground_truth": "n/a",
            },
        ],
    )
    monkeypatch.setattr(benchmark_runner, "GOLDEN_DATASET", dataset)
    store = FakeStore({"present"})

    class ReachedService(Exception):
        pass

    with (
        patch.object(benchmark_runner, "create_vector_store", return_value=store),
        patch.object(benchmark_runner, "RagService", side_effect=ReachedService),
        pytest.raises(ReachedService),
    ):
        benchmark_runner.main(["--ids", "1", "--run-id", "selection-test"])

