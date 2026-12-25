"""Unit tests for ``ensure_index`` dimension verification (fail loudly)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from core.vector_store.local_redis import LocalRedisVectorStore
from core.vector_store.upstash_vector import UpstashVectorStore


def local_info(dim: int | None) -> dict:
    attributes = [
        [b"identifier", b"chunk_id", b"attribute", b"chunk_id", b"type", b"TAG"],
    ]
    if dim is not None:
        attributes.append(
            [
                b"identifier",
                b"embedding",
                b"attribute",
                b"embedding",
                b"type",
                b"VECTOR",
                b"algorithm",
                b"HNSW",
                b"data_type",
                b"FLOAT32",
                b"dim",
                dim,
                b"distance_metric",
                b"COSINE",
            ]
        )
    return {"index_name": "rag_chunks_idx", "attributes": attributes}


class FakeFt:
    def __init__(self, info: dict) -> None:
        self._info = info

    def info(self) -> dict:
        return self._info


class FakeInfoRedis:
    def __init__(self, info: dict) -> None:
        self._info = info

    def ft(self, name: str) -> FakeFt:
        return FakeFt(self._info)


def test_local_ensure_index_raises_when_stored_dim_differs():
    store = LocalRedisVectorStore(FakeInfoRedis(local_info(4)))

    with pytest.raises(RuntimeError) as exc:
        store.ensure_index(8)

    message = str(exc.value)
    assert "4" in message and "8" in message
    assert "rag_chunks_idx" in message


def test_local_ensure_index_passes_when_dims_match():
    store = LocalRedisVectorStore(FakeInfoRedis(local_info(8)))

    store.ensure_index(8)  # must not raise


def test_local_ensure_index_raises_when_dim_unreadable():
    store = LocalRedisVectorStore(FakeInfoRedis(local_info(None)))

    with pytest.raises(RuntimeError):
        store.ensure_index(8)


class FakeInfoResponse:
    def __init__(self, status_code: int, body: dict | None = None) -> None:
        self.status_code = status_code
        self._body = body or {}
        self.text = ""

    def json(self) -> dict:
        return self._body


class FakeInfoClient:
    def __init__(self, response: FakeInfoResponse) -> None:
        self._response = response
        self.calls: list[dict] = []

    def get(self, path: str, *, timeout: int) -> FakeInfoResponse:
        self.calls.append({"path": path, "timeout": timeout})
        return self._response


def make_upstash(response: FakeInfoResponse):
    fake = FakeInfoClient(response)
    with patch("core.vector_store.upstash_vector.httpx.Client") as client_cls:
        client_cls.return_value = fake
        store = UpstashVectorStore(url="https://vector.example", token="token")
    return store, fake


def test_upstash_ensure_index_raises_when_stored_dim_differs():
    store, fake = make_upstash(FakeInfoResponse(200, {"result": {"dimension": 384}}))

    with pytest.raises(RuntimeError) as exc:
        store.ensure_index(8)

    message = str(exc.value)
    assert "384" in message and "8" in message
    assert "rag_chunks_idx" in message
    [call] = fake.calls
    assert call["path"] == "/info"
    assert call["timeout"] == 10


def test_upstash_ensure_index_proceeds_when_index_absent():
    store, _ = make_upstash(FakeInfoResponse(404))

    store.ensure_index(8)  # must not raise


def test_upstash_ensure_index_passes_when_dims_match():
    store, _ = make_upstash(FakeInfoResponse(200, {"result": {"dimension": 8}}))

    store.ensure_index(8)  # must not raise
