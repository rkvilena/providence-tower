"""Unit tests for the read-only chunk existence capability on vector stores."""

from __future__ import annotations

from unittest.mock import patch

from core.vector_store.local_redis import LocalRedisVectorStore
from core.vector_store.upstash_vector import UpstashVectorStore


class FakePipeline:
    def __init__(self, present: set[str]) -> None:
        self.present = present
        self.exists_calls: list[str] = []

    def exists(self, key: str) -> None:
        self.exists_calls.append(key)

    def execute(self) -> list[int]:
        return [1 if key in self.present else 0 for key in self.exists_calls]


class FakeRedis:
    def __init__(self, present: set[str]) -> None:
        self.present = present
        self.pipelines: list[FakePipeline] = []

    def pipeline(self, transaction: bool = True) -> FakePipeline:
        pipeline = FakePipeline(self.present)
        self.pipelines.append(pipeline)
        return pipeline


def test_local_existing_ids_returns_only_present_subset():
    client = FakeRedis({"rag:chunk:a", "rag:chunk:c"})
    store = LocalRedisVectorStore(client)

    result = store.existing_ids(["a", "b", "c"])

    assert result == {"a", "c"}
    [pipeline] = client.pipelines
    assert pipeline.exists_calls == ["rag:chunk:a", "rag:chunk:b", "rag:chunk:c"]


def test_local_existing_ids_empty_input_skips_store_call():
    client = FakeRedis(set())
    store = LocalRedisVectorStore(client)

    assert store.existing_ids([]) == set()
    assert client.pipelines == []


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


def test_upstash_existing_ids_maps_null_placeholders_to_absent():
    store, fake = make_upstash([{"id": "a"}, None, {"id": "c"}])

    result = store.existing_ids(["a", "b", "c"])

    assert result == {"a", "c"}
    [call] = fake.calls
    assert call["path"] == "/fetch/"
    assert call["json"]["ids"] == ["a", "b", "c"]
    assert call["json"]["includeMetadata"] is False
    assert call["json"]["includeVectors"] is False
    assert call["timeout"] == 30


def test_upstash_existing_ids_returns_empty_for_all_absent():
    store, _ = make_upstash([None, None])

    assert store.existing_ids(["a", "b"]) == set()


def test_upstash_existing_ids_empty_input_skips_http_call():
    store, fake = make_upstash([])

    assert store.existing_ids([]) == set()
    assert fake.calls == []
