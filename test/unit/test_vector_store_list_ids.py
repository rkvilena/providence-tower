"""Unit tests for chunk-id enumeration (``list_ids``) on vector stores."""

from __future__ import annotations

from unittest.mock import patch

from core.vector_store.local_redis import LocalRedisVectorStore
from core.vector_store.upstash_vector import UpstashVectorStore


class FakeScanRedis:
    def __init__(self, keys: list) -> None:
        self.keys = keys
        self.matches: list[str | None] = []

    def scan_iter(self, match: str | None = None):
        self.matches.append(match)
        for key in self.keys:
            yield key


def test_local_list_ids_strips_prefix_and_ignores_other_keys():
    client = FakeScanRedis(
        [b"rag:chunk:a", "rag:chunk:b", "rag:other:c", b"rag:chunk:cc"]
    )
    store = LocalRedisVectorStore(client)

    assert store.list_ids() == {"a", "b", "cc"}
    assert client.matches == ["rag:chunk:*"]


def test_local_list_ids_honours_custom_prefix():
    client = FakeScanRedis(["probe:reconcile:1", "probe:reconcile:2", "rag:chunk:3"])
    store = LocalRedisVectorStore(client, key_prefix="probe:reconcile:")

    assert store.list_ids() == {"1", "2"}
    assert client.matches == ["probe:reconcile:*"]


class FakeResponse:
    def __init__(self, body: dict) -> None:
        self._body = body

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._body


class FakeRangeClient:
    def __init__(self, pages: list[dict]) -> None:
        self.pages = list(pages)
        self.calls: list[dict] = []

    def post(self, path: str, *, json: dict, timeout: int) -> FakeResponse:
        self.calls.append({"path": path, "json": json, "timeout": timeout})
        return FakeResponse(self.pages.pop(0))


def make_upstash(pages: list[dict]):
    fake = FakeRangeClient(pages)
    with patch("core.vector_store.upstash_vector.httpx.Client") as client_cls:
        client_cls.return_value = fake
        store = UpstashVectorStore(url="https://vector.example", token="token")
    return store, fake


def test_upstash_list_ids_follows_cursor_across_pages():
    store, fake = make_upstash(
        [
            {"result": {"nextCursor": "page-2", "vectors": [{"id": "a"}, {"id": "b"}]}},
            {"result": {"nextCursor": "", "vectors": [{"id": "c"}]}},
        ]
    )

    assert store.list_ids() == {"a", "b", "c"}
    assert [call["path"] for call in fake.calls] == ["/range/", "/range/"]
    assert [call["json"]["cursor"] for call in fake.calls] == ["0", "page-2"]
    assert fake.calls[0]["json"]["limit"] == 1000
    assert fake.calls[0]["timeout"] == 30


def test_upstash_list_ids_empty_index_returns_empty_set():
    store, fake = make_upstash([{"result": {"nextCursor": "", "vectors": []}}])

    assert store.list_ids() == set()
    assert len(fake.calls) == 1
