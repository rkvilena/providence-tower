"""Unit tests for the chunk deletion capability on vector stores."""

from __future__ import annotations

from unittest.mock import patch

from core.vector_store.local_redis import LocalRedisVectorStore
from core.vector_store.upstash_vector import UpstashVectorStore


class FakeDeletePipeline:
    def __init__(self, present: set[str]) -> None:
        self.present = present
        self.delete_calls: list[str] = []

    def delete(self, key: str) -> None:
        self.delete_calls.append(key)

    def execute(self) -> list[int]:
        results = []
        for key in self.delete_calls:
            if key in self.present:
                self.present.discard(key)
                results.append(1)
            else:
                results.append(0)
        return results


class FakeDeleteRedis:
    def __init__(self, present: set[str]) -> None:
        self.present = set(present)
        self.pipelines: list[FakeDeletePipeline] = []

    def pipeline(self, transaction: bool = True) -> FakeDeletePipeline:
        pipeline = FakeDeletePipeline(self.present)
        self.pipelines.append(pipeline)
        return pipeline


def test_local_delete_ids_sums_actual_removals_and_prefixes_keys():
    client = FakeDeleteRedis({"rag:chunk:a", "rag:chunk:c"})
    store = LocalRedisVectorStore(client)

    result = store.delete_ids(["a", "b", "c"])

    assert result == 2
    [pipeline] = client.pipelines
    assert pipeline.delete_calls == ["rag:chunk:a", "rag:chunk:b", "rag:chunk:c"]


def test_local_delete_ids_empty_input_skips_store_call():
    client = FakeDeleteRedis(set())
    store = LocalRedisVectorStore(client)

    assert store.delete_ids([]) == 0
    assert client.pipelines == []


def test_local_delete_ids_batches_at_1000():
    ids = [f"id{i}" for i in range(2500)]
    client = FakeDeleteRedis({f"rag:chunk:{chunk_id}" for chunk_id in ids})
    store = LocalRedisVectorStore(client)

    assert store.delete_ids(ids) == 2500
    assert [len(pipeline.delete_calls) for pipeline in client.pipelines] == [
        1000,
        1000,
        500,
    ]


class FakeResponse:
    def __init__(self, body: dict) -> None:
        self._body = body

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._body


class FakeUpstashClient:
    def __init__(self, responses: list[dict]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def post(self, path: str, *, json: dict, timeout: int) -> FakeResponse:
        self.calls.append({"path": path, "json": json, "timeout": timeout})
        body = self.responses.pop(0) if self.responses else {}
        return FakeResponse(body)


def make_upstash(responses: list[dict]):
    fake = FakeUpstashClient(responses)
    with patch("core.vector_store.upstash_vector.httpx.Client") as client_cls:
        client_cls.return_value = fake
        store = UpstashVectorStore(url="https://vector.example", token="token")
    return store, fake


def test_upstash_delete_ids_posts_ids_and_returns_deleted_count():
    store, fake = make_upstash([{"result": {"deleted": 2}}])

    result = store.delete_ids(["a", "b", "c"])

    assert result == 2
    [call] = fake.calls
    assert call["path"] == "/delete"
    assert call["json"] == {"ids": ["a", "b", "c"]}
    assert call["timeout"] == 30


def test_upstash_delete_ids_empty_input_skips_http_call():
    store, fake = make_upstash([])

    assert store.delete_ids([]) == 0
    assert fake.calls == []


def test_upstash_delete_ids_batches_at_1000():
    ids = [f"id{i}" for i in range(1500)]
    store, fake = make_upstash(
        [{"result": {"deleted": 1000}}, {"result": {"deleted": 500}}]
    )

    assert store.delete_ids(ids) == 1500
    assert [len(call["json"]["ids"]) for call in fake.calls] == [1000, 500]


def test_upstash_delete_ids_falls_back_to_batch_size_without_count():
    store, fake = make_upstash([{}])

    assert store.delete_ids(["a", "b"]) == 2
    [call] = fake.calls
    assert call["json"] == {"ids": ["a", "b"]}
