from __future__ import annotations

import logging

from core.env import settings
from core.rag.history import RedisHistoryStore
from core.rag.schema import RagState

LOGGER = logging.getLogger(__name__)


class ContextNode:
    """Final node — persists completed Q&A turns to optional session history."""

    def __init__(
        self,
        history_store: RedisHistoryStore | None = None,
        *,
        history_window: int | None = None,
        ttl_seconds: int | None = None,
    ) -> None:
        self.history_store = history_store
        self.history_window = (
            history_window
            if history_window is not None
            else settings.RAG_HISTORY_WINDOW
        )
        self.ttl_seconds = (
            ttl_seconds
            if ttl_seconds is not None
            else settings.RAG_SESSION_TTL_SECONDS
        )

    def run(self, state: RagState) -> RagState:
        if self.history_store is None:
            return state

        question_text = (state.user_query or "").strip()
        response_text = (state.thinker_state.response or "").strip()
        if not question_text or not response_text:
            return state

        try:
            self.history_store.append_turn(
                state.session_id,
                question=question_text,
                answer=response_text,
                history_window=self.history_window,
                ttl_seconds=self.ttl_seconds,
            )
            state.history = self.history_store.load_history(state.session_id)
            state.add_trace(f"Persisted session history turns={len(state.history)}.")
        except Exception as exc:
            LOGGER.warning("Failed to persist session history: %s", exc)
            state.add_trace(f"Failed to persist session history: {exc}")

        return state
