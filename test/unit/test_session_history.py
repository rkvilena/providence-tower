from __future__ import annotations

import json

import pytest

from core.api.schemas import build_chat_response
from core.api.service import RagService
from core.env import settings
from core.rag import rag_graph as rag_graph_module
from core.rag.context import ContextNode
from core.rag.history import RedisHistoryStore
from core.rag.rag_graph import RagGraph
from core.rag.schema import (
    FetcherState,
    HistoryTurn,
    PlannerState,
    RagState,
    ThinkerState,
)

_RESPONSE_KEYS = {
    "session_id",
    "response",
    "sufficient",
    "used_chunk_ids",
    "debug_trace",
    "node_latencies_ms",
    "planner",
    "chunk_count",
}


class _FakePipeline:
    def __init__(self, client: _FakeRedis) -> None:
        self.client = client
        self.commands: list[tuple] = []

    def rpush(self, key: str, value: str) -> _FakePipeline:
        self.commands.append(("rpush", key, value))
        return self

    def ltrim(self, key: str, start: int, stop: int) -> _FakePipeline:
        self.commands.append(("ltrim", key, start, stop))
        return self

    def expire(self, key: str, seconds: int) -> _FakePipeline:
        self.commands.append(("expire", key, seconds))
        return self

    def execute(self) -> list[bool]:
        self.client.executed.extend(self.commands)
        results = []
        for command in self.commands:
            handler = getattr(self.client, f"_{command[0]}")
            results.append(handler(*command[1:]))
        return results


class _FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, list[str]] = {}
        self.ttls: dict[str, int] = {}
        self.executed: list[tuple] = []
        self.pipeline_transactions: list[bool] = []

    def ping(self) -> bool:
        return True

    def pipeline(self, transaction: bool = True) -> _FakePipeline:
        self.pipeline_transactions.append(transaction)
        return _FakePipeline(self)

    def lrange(self, key: str, start: int, stop: int) -> list[str]:
        items = list(self.data.get(key, []))
        if start < 0:
            start += len(items)
        if stop < 0:
            stop += len(items)
        start = max(start, 0)
        return items[start : stop + 1] if stop >= 0 else []

    def delete(self, key: str) -> int:
        self.ttls.pop(key, None)
        return 1 if self.data.pop(key, None) is not None else 0

    def _rpush(self, key: str, value: str) -> int:
        self.data.setdefault(key, []).append(value)
        return len(self.data[key])

    def _ltrim(self, key: str, start: int, stop: int) -> bool:
        items = self.data.get(key, [])
        if start < 0:
            start += len(items)
        if stop < 0:
            stop += len(items)
        start = max(start, 0)
        self.data[key] = items[start : stop + 1] if stop >= 0 else []
        return True

    def _expire(self, key: str, seconds: int) -> bool:
        self.ttls[key] = seconds
        return True


class _FakeHistoryStore:
    def __init__(
        self,
        initial: list[HistoryTurn] | None = None,
        *,
        fail_append: bool = False,
        fail_load: bool = False,
    ) -> None:
        self.turns = list(initial or [])
        self.append_calls: list[dict] = []
        self.load_calls: list[str] = []
        self.events: list[str] = []
        self.fail_append = fail_append
        self.fail_load = fail_load

    def append_turn(
        self,
        session_id: str,
        *,
        question: str,
        answer: str,
        history_window: int,
        ttl_seconds: int,
    ) -> None:
        self.events.append("append")
        self.append_calls.append(
            {
                "session_id": session_id,
                "question": question,
                "answer": answer,
                "history_window": history_window,
                "ttl_seconds": ttl_seconds,
            }
        )
        if self.fail_append:
            raise RuntimeError("redis down")
        self.turns.append(HistoryTurn(q=question, a=answer))
        self.turns = self.turns[-history_window:]

    def load_history(self, session_id: str) -> list[HistoryTurn]:
        self.events.append("load")
        self.load_calls.append(session_id)
        if self.fail_load:
            raise RuntimeError("redis load down")
        return list(self.turns)


def _install_stub_nodes(monkeypatch, *, answer: str = "Adol is the protagonist."):
    class StubPlanner:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def run(self, state: RagState) -> RagState:
            state.planner_state = PlannerState(
                condensed_query="adol",
                planned_queries=["adol"],
                source="manual",
            )
            return state

    class StubFetcher:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def run(self, state: RagState) -> RagState:
            state.fetcher_state = FetcherState()
            return state

    class StubThinker:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def run(self, state: RagState, *, on_delta=None) -> RagState:
            if on_delta is not None and answer:
                on_delta(answer)
            state.thinker_state = ThinkerState(sufficient=True, response=answer)
            return state

    monkeypatch.setattr(rag_graph_module, "PlannerNode", StubPlanner)
    monkeypatch.setattr(rag_graph_module, "FetcherNode", StubFetcher)
    monkeypatch.setattr(rag_graph_module, "ThinkerNode", StubThinker)


def _state(session_id: str = "sess-1", query: str = "Who is Adol?") -> RagState:
    state = RagState(session_id=session_id, user_query=query)
    state.thinker_state = ThinkerState(response="Adol is the protagonist.")
    return state


# ---- Redis history store ---------------------------------------------------


def test_redis_history_store_pins_key_window_and_ttl_operations() -> None:
    client = _FakeRedis()
    store = RedisHistoryStore(client=client)

    for index in range(1, 4):
        store.append_turn(
            "abc123",
            question=f"Q{index}",
            answer=f"A{index}",
            history_window=2,
            ttl_seconds=300,
        )

    key = "rag:session:abc123:history"
    assert client.executed[:3] == [
        (
            "rpush",
            key,
            json.dumps({"q": "Q1", "a": "A1"}, ensure_ascii=False),
        ),
        ("ltrim", key, -2, -1),
        ("expire", key, 300),
    ]
    assert client.pipeline_transactions == [False, False, False]
    assert client.data[key] == [
        json.dumps({"q": "Q2", "a": "A2"}, ensure_ascii=False),
        json.dumps({"q": "Q3", "a": "A3"}, ensure_ascii=False),
    ]
    assert client.ttls[key] == 300
    assert store.load_history("abc123") == [
        HistoryTurn(q="Q2", a="A2"),
        HistoryTurn(q="Q3", a="A3"),
    ]


# ---- ContextNode -----------------------------------------------------------


def test_context_node_persists_trimmed_turn_and_refreshes_history() -> None:
    prior = HistoryTurn(q="Old Q", a="Old A")
    store = _FakeHistoryStore(initial=[prior])
    state = RagState(session_id="sess-1", user_query="  New Q  ", history=[prior])
    state.thinker_state = ThinkerState(response="  New A  ")
    node = ContextNode(store, history_window=2, ttl_seconds=60)

    result = node.run(state)

    assert result is state
    assert store.append_calls == [
        {
            "session_id": "sess-1",
            "question": "New Q",
            "answer": "New A",
            "history_window": 2,
            "ttl_seconds": 60,
        }
    ]
    assert store.load_calls == ["sess-1"]
    assert result.history == [prior, HistoryTurn(q="New Q", a="New A")]
    assert "Persisted session history turns=2." in result.debug_trace[-1]


@pytest.mark.parametrize(
    ("query", "response"),
    [
        ("", "Adol is the protagonist."),
        ("   ", "Adol is the protagonist."),
        ("Who is Adol?", ""),
        ("Who is Adol?", "   "),
    ],
)
def test_context_node_skips_invalid_turns(query: str, response: str) -> None:
    store = _FakeHistoryStore()
    state = RagState(session_id="sess-1", user_query=query)
    state.thinker_state = ThinkerState(response=response)
    node = ContextNode(store, history_window=2, ttl_seconds=60)

    result = node.run(state)

    assert result is state
    assert store.append_calls == []
    assert store.load_calls == []
    assert result.history == []
    assert result.debug_trace == []


def test_context_node_without_store_is_noop() -> None:
    state = _state()

    result = ContextNode().run(state)

    assert result is state
    assert result.history == []
    assert result.debug_trace == []


def test_context_node_append_failure_is_fail_soft() -> None:
    prior = HistoryTurn(q="Old Q", a="Old A")
    store = _FakeHistoryStore(initial=[prior], fail_append=True)
    state = RagState(session_id="sess-1", user_query="Who is Adol?", history=[prior])
    state.thinker_state = ThinkerState(response="Adol is the protagonist.")
    node = ContextNode(store, history_window=2, ttl_seconds=60)

    result = node.run(state)

    assert result is state
    assert result.history == [prior]
    assert store.load_calls == []
    assert "Failed to persist session history: redis down" in result.debug_trace[-1]


def test_context_node_load_failure_is_fail_soft() -> None:
    store = _FakeHistoryStore(fail_load=True)
    state = _state()
    node = ContextNode(store, history_window=2, ttl_seconds=60)

    result = node.run(state)

    assert result is state
    assert len(store.append_calls) == 1
    assert result.history == []
    assert (
        "Failed to persist session history: redis load down" in (result.debug_trace[-1])
    )


# ---- RagGraph wiring -------------------------------------------------------


def test_rag_graph_wires_history_settings_into_context_node(monkeypatch) -> None:
    _install_stub_nodes(monkeypatch, answer="Adol is the hero.")
    store = _FakeHistoryStore()
    graph = RagGraph(
        vector_store=object(),
        history_store=store,
        history_window=5,
        ttl_seconds=77,
    )

    result = graph.run(RagState(session_id="sess-1", user_query="Who is Adol?"))

    assert store.append_calls == [
        {
            "session_id": "sess-1",
            "question": "Who is Adol?",
            "answer": "Adol is the hero.",
            "history_window": 5,
            "ttl_seconds": 77,
        }
    ]
    assert result.history == [HistoryTurn(q="Who is Adol?", a="Adol is the hero.")]


def test_rag_graph_stream_context_state_has_refreshed_history(monkeypatch) -> None:
    _install_stub_nodes(monkeypatch, answer="Adol is the hero.")
    store = _FakeHistoryStore()
    graph = RagGraph(
        vector_store=object(),
        history_store=store,
        history_window=5,
        ttl_seconds=77,
    )

    updates = list(
        graph.stream(RagState(session_id="sess-1", user_query="Who is Adol?"))
    )

    assert [name for name, _ in updates] == ["planner", "fetcher", "thinker", "context"]
    context_state = updates[-1][1]
    assert context_state.history == [
        HistoryTurn(q="Who is Adol?", a="Adol is the hero.")
    ]
    assert len(store.append_calls) == 1


# ---- RagService flows ------------------------------------------------------


def _make_service(
    monkeypatch,
    *,
    store: _FakeHistoryStore | None,
    answer: str = "Adol is the hero.",
    window: int = 7,
    ttl_seconds: int = 321,
) -> RagService:
    _install_stub_nodes(monkeypatch, answer=answer)
    monkeypatch.setattr(settings, "RAG_HISTORY_WINDOW", window)
    monkeypatch.setattr(settings, "RAG_SESSION_TTL_SECONDS", ttl_seconds)
    service = RagService()
    service._vector_store = object()
    service._history_store = store
    service._init_rag()
    return service


def _stream_events(service: RagService, *, query: str, session_id: str):
    return [
        (event.event, event.data)
        for event in service.stream_rag(query=query, session_id=session_id)
    ]


def test_run_rag_persists_once_and_returns_refreshed_history(monkeypatch) -> None:
    prior = HistoryTurn(q="Prior Q", a="Prior A")
    store = _FakeHistoryStore(initial=[prior])
    service = _make_service(monkeypatch, store=store, answer="Adol is the hero.")

    result = service.run_rag(query="Who is Adol?", session_id="sess-1")

    assert store.events == ["load", "append", "load"]
    assert store.append_calls == [
        {
            "session_id": "sess-1",
            "question": "Who is Adol?",
            "answer": "Adol is the hero.",
            "history_window": 7,
            "ttl_seconds": 321,
        }
    ]
    assert result.history == [
        prior,
        HistoryTurn(q="Who is Adol?", a="Adol is the hero."),
    ]
    assert result.thinker_state.response == "Adol is the hero."
    assert "Persisted session history turns=2." in result.debug_trace[-1]

    payload = build_chat_response(result).model_dump()
    assert set(payload) == _RESPONSE_KEYS
    assert payload["session_id"] == "sess-1"
    assert payload["response"] == "Adol is the hero."
    assert "Persisted session history turns=2." in payload["debug_trace"][-1]


def test_stream_rag_persists_once_and_final_answer_has_refreshed_history(
    monkeypatch,
) -> None:
    prior = HistoryTurn(q="Prior Q", a="Prior A")
    store = _FakeHistoryStore(initial=[prior])
    service = _make_service(monkeypatch, store=store, answer="Adol is the hero.")

    events = _stream_events(service, query="Who is Adol?", session_id="sess-1")

    assert store.events == ["load", "append", "load"]
    assert store.append_calls == [
        {
            "session_id": "sess-1",
            "question": "Who is Adol?",
            "answer": "Adol is the hero.",
            "history_window": 7,
            "ttl_seconds": 321,
        }
    ]
    names = [name for name, _ in events]
    assert "answer_delta" in names
    assert names[-2:] == ["final_answer", "pipeline_completed"]

    final = dict(events)["final_answer"]
    assert set(final) == _RESPONSE_KEYS
    assert final["session_id"] == "sess-1"
    assert final["response"] == "Adol is the hero."
    assert "Persisted session history turns=2." in final["debug_trace"][-1]


def test_run_rag_empty_turn_skips_append_and_returns_answer(monkeypatch) -> None:
    store = _FakeHistoryStore()
    service = _make_service(monkeypatch, store=store, answer="   ")

    result = service.run_rag(query="Who is Adol?", session_id="sess-1")

    assert store.append_calls == []
    assert result.thinker_state.response == "   "
    assert set(build_chat_response(result).model_dump()) == _RESPONSE_KEYS


def test_stream_rag_empty_turn_skips_append_and_sends_final_answer(monkeypatch) -> None:
    store = _FakeHistoryStore()
    service = _make_service(monkeypatch, store=store, answer="")

    events = _stream_events(service, query="   ", session_id="sess-1")

    assert store.append_calls == []
    final = dict(events)["final_answer"]
    assert set(final) == _RESPONSE_KEYS
    assert final["session_id"] == "sess-1"
    assert final["response"] == ""


def test_run_rag_without_history_store_delivers_response(monkeypatch) -> None:
    service = _make_service(monkeypatch, store=None, answer="Adol is the hero.")

    result = service.run_rag(query="Who is Adol?", session_id="sess-1")

    assert result.history == []
    assert result.thinker_state.response == "Adol is the hero."
    assert set(build_chat_response(result).model_dump()) == _RESPONSE_KEYS


def test_stream_rag_without_history_store_delivers_final_answer(monkeypatch) -> None:
    service = _make_service(monkeypatch, store=None, answer="Adol is the hero.")

    events = _stream_events(service, query="Who is Adol?", session_id="sess-1")

    final = dict(events)["final_answer"]
    assert set(final) == _RESPONSE_KEYS
    assert final["response"] == "Adol is the hero."


def test_run_rag_storage_failure_is_fail_soft(monkeypatch) -> None:
    store = _FakeHistoryStore(fail_append=True)
    service = _make_service(monkeypatch, store=store, answer="Adol is the hero.")

    result = service.run_rag(query="Who is Adol?", session_id="sess-1")

    assert len(store.append_calls) == 1
    assert result.thinker_state.response == "Adol is the hero."
    assert result.history == []
    assert "Failed to persist session history: redis down" in result.debug_trace[-1]


def test_stream_rag_storage_failure_is_fail_soft(monkeypatch) -> None:
    store = _FakeHistoryStore(fail_append=True)
    service = _make_service(monkeypatch, store=store, answer="Adol is the hero.")

    events = _stream_events(service, query="Who is Adol?", session_id="sess-1")

    assert len(store.append_calls) == 1
    final = dict(events)["final_answer"]
    assert final["response"] == "Adol is the hero."
    assert "Failed to persist session history: redis down" in final["debug_trace"][-1]
