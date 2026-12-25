"""Unit tests for stored ``content_hash`` read-back on vector stores."""

from __future__ import annotations

from unittest.mock import patch

from core.vector_store.local_redis import LocalRedisVectorStore
from core.vector_store.upstash_vector import UpstashVectorStore


class FakeHashPipeline:
    def __init__(self, store: dict[str, str | None]) -> None:
        self.store = store
        self.commands: list[tuple[str, str]] = []

    def exists(self, key: str) -> None:
        self.commands.append(("exists", key))

    def hget(self, key: str, field: str) -> None:
        self.commands.append(("hget", key))

    def execute(self) -> list:
        results: list = []
        for kind, key in self.commands:
            if kind == "exists":
                results.append(1 if key in self.store else 0)
            else:
                results.append(self.store.get(key))
        return results


class FakeHashRedis:
    def __init__(self, store: dict[str, str | None]) -> None:
        self.store = dict(store)
        self.pipelines: list[FakeHashPipeline] = []

    def pipeline(self, transaction: bool = True) -> FakeHashPipeline:
        pipeline = FakeHashPipeline(self.store)
        self.pipelines.append(pipeline)
        return pipeline


def test_local_stored_hashes_returns_present_entries_with_hash_or_none():
    client = FakeHashRedis({"rag:chunk:a": "hash-a", "rag:chunk:b": None})
    store = LocalRedisVectorStore(client)

    result = store.stored_hashes(["a", "b", "c"])

    assert result == {"a": "hash-a", "b": None}
    [pipeline] = client.pipelines
    assert pipeline.commands == [
        ("exists", "rag:chunk:a"),
        ("hget", "rag:chunk:a"),
        ("exists", "rag:chunk:b"),
        ("hget", "rag:chunk:b"),
        ("exists", "rag:chunk:c"),
        ("hget", "rag:chunk:c"),
    ]


def test_local_stored_hashes_empty_input_skips_store_call():
    client = FakeHashRedis({})
    store = LocalRedisVectorStore(client)

    assert store.stored_hashes([]) == {}
    assert client.pipelines == []


def test_local_stored_hashes_batches_at_1000():
    ids = [f"id{i}" for i in range(2500)]
    client = FakeHashRedis(
        {f"rag:chunk:{chunk_id}": f"h{i}" for i, chunk_id in enumerate(ids)}
    )
    store = LocalRedisVectorStore(client)

    result = store.stored_hashes(ids)

    assert len(result) == 2500
    assert [len(pipeline.commands) for pipeline in client.pipelines] == [
        2000,
        2000,
        1000,
    ]


class FakeResponse:
    def __init__(self, body: dict) -> None:
        self._body = body

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._body


class FakeUpstashClient:
    def __init__(self, result: list) -> None:
        self.result = result
        self.calls: list[dict] = []

    def post(self, path: str, *, json: dict, timeout: int) -> FakeResponse:
        self.calls.append({"path": path, "json": json, "timeout": timeout})
        return FakeResponse({"result": self.result})


def make_upstash(result: list):
    fake = FakeUpstashClient(result)
    with patch("core.vector_store.upstash_vector.httpx.Client") as client_cls:
        client_cls.return_value = fake
        store = UpstashVectorStore(url="https://vector.example", token="token")
    return store, fake


def test_upstash_stored_hashes_reads_metadata_hash_and_omits_absent():
    store, fake = make_upstash(
        [
            {"id": "a", "metadata": {"content_hash": "hash-a"}},
            None,
            {"id": "c", "metadata": {}},
        ]
    )

    result = store.stored_hashes(["a", "b", "c"])

    assert result == {"a": "hash-a", "c": None}
    [call] = fake.calls
    assert call["path"] == "/fetch/"
    assert call["json"]["ids"] == ["a", "b", "c"]
    assert call["json"]["includeMetadata"] is True
    assert call["json"]["includeVectors"] is False
    assert call["timeout"] == 30


def test_upstash_stored_hashes_empty_input_skips_http_call():
    store, fake = make_upstash([])

    assert store.stored_hashes([]) == {}
    assert fake.calls == []


def test_upstash_stored_hashes_batches_at_1000():
    ids = [f"id{i}" for i in range(1500)]
    store, fake = make_upstash(
        [{"id": chunk_id, "metadata": {}} for chunk_id in ids[:1000]]
        + [{"id": chunk_id, "metadata": {}} for chunk_id in ids[1000:]]
    )

    result = store.stored_hashes(ids)

    assert len(result) == 1500
    assert [len(call["json"]["ids"]) for call in fake.calls] == [1000, 500]
