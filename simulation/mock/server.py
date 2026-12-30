"""Local HTTP mock standing in for Cloudflare Workers AI and OpenAI.

Serves Cloudflare-style embedding/rerank envelopes and OpenAI-style structured
chat completions with configurable per-stage delays and request counters.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

if __package__ is None or __package__ == "":
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from simulation.delay_profile import (  # noqa: E402
    DEFAULT_PROFILE_PATH,
    load_profile,
)
from simulation.fixtures.embedding import (  # noqa: E402
    EMBEDDING_DIMENSIONS,
    embed_text,
)
from simulation.fixtures.loader import (  # noqa: E402
    DEFAULT_FIXTURE_SET_PATH,
    find_record,
    load_fixture_set,
)

EMBED_MODEL_ID = "@cf/baai/bge-small-en-v1.5"
RERANK_MODEL_ID = "@cf/baai/bge-reranker-base"
COUNTER_KEYS = (
    "cloudflare:embed",
    "cloudflare:rerank",
    "openai:planner",
    "openai:thinker",
    "openai:stream_rejected",
)


class MockState:
    """Shared counters and configuration for the mock server handlers."""

    def __init__(self, profile: dict[str, Any], records: list[dict[str, Any]]) -> None:
        self.profile = profile
        self.records = records
        self.stages = profile["stages"]
        self._lock = threading.Lock()
        self.counts = {key: 0 for key in COUNTER_KEYS}

    def bump(self, key: str) -> None:
        with self._lock:
            self.counts[key] = self.counts.get(key, 0) + 1

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self.counts)

    def sleep_stage(self, stage: str) -> None:
        delay_ms = float(self.stages.get(stage, 0.0))
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)


def _collect_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        parts: list[str] = []
        for item in value.values():
            parts.extend(_collect_strings(item))
        return parts
    if isinstance(value, list):
        parts = []
        for item in value:
            parts.extend(_collect_strings(item))
        return parts
    return []


def _planner_payload(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "condensed_query": record["planned_queries"][0],
        "planned_queries": list(record["planned_queries"]),
        "entities": list(record.get("entities", [])),
        "reasoning": ["simulation fixture planner response"],
        "source": "llm",
    }


def _thinker_payload(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "sufficient": True,
        "used_chunk_ids": [str(chunk["chunk_id"]) for chunk in record["chunks"]],
        "response": record["answer"],
        "reasoning": [],
    }


def _schema_name(payload: dict[str, Any]) -> str:
    response_format = payload.get("response_format")
    if isinstance(response_format, dict):
        json_schema = response_format.get("json_schema")
        if isinstance(json_schema, dict) and json_schema.get("name"):
            return str(json_schema["name"])
        if response_format.get("name"):
            return str(response_format["name"])
    return ""


def _tool_name(payload: dict[str, Any]) -> str:
    tools = payload.get("tools")
    if isinstance(tools, list) and tools:
        first = tools[0]
        if isinstance(first, dict):
            function = first.get("function")
            if isinstance(function, dict) and function.get("name"):
                return str(function["name"])
            if first.get("name"):
                return str(first["name"])
    return ""


class MockHandler(BaseHTTPRequestHandler):
    server_version = "SimulationMock/1.0"
    state: MockState

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep the request log quiet; counters are exposed via /__stats.
        return

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw:
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path == "/healthz":
            self._send_json(200, {"status": "ok"})
            return
        if path == "/__stats":
            self._send_json(
                200,
                {
                    "counts": self.state.snapshot(),
                    "source": self.state.profile.get("source", "uncalibrated"),
                    "stages": dict(self.state.stages),
                },
            )
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path.startswith("/client/v4/accounts/"):
            self._handle_cloudflare(path)
            return
        if path == "/v1/chat/completions":
            self._handle_chat_completions()
            return
        self._send_json(404, {"error": "not found"})

    def _handle_cloudflare(self, path: str) -> None:
        prefix = "/client/v4/accounts/"
        rest = path[len(prefix) :]
        parts = rest.split("/ai/run/", 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            self._send_json(404, {"error": "not found"})
            return
        model_id = unquote(parts[1])
        payload = self._read_json()

        if model_id == EMBED_MODEL_ID:
            self.state.bump("cloudflare:embed")
            self.state.sleep_stage("embedding_ms")
            texts = payload.get("text")
            if isinstance(texts, str):
                texts = [texts]
            if not isinstance(texts, list):
                texts = []
            vectors = [embed_text(str(text)) for text in texts]
            result = {
                "data": vectors,
                "shape": [len(vectors), EMBEDDING_DIMENSIONS],
            }
            self._send_json(
                200,
                {"success": True, "errors": [], "messages": [], "result": result},
            )
            return

        if model_id == RERANK_MODEL_ID:
            self.state.bump("cloudflare:rerank")
            self.state.sleep_stage("rerank_ms")
            contexts = payload.get("contexts")
            count = len(contexts) if isinstance(contexts, list) else 0
            denominator = max(count, 1)
            results = [
                {
                    "id": index,
                    "score": round(1.0 - (index / denominator) * 0.5, 6),
                }
                for index in range(count)
            ]
            self._send_json(
                200,
                {"success": True, "errors": [], "messages": [], "result": results},
            )
            return

        self._send_json(
            404,
            {
                "success": False,
                "errors": [
                    {
                        "code": 404,
                        "message": f"Model {model_id} is not served by the simulation mock",
                    }
                ],
                "messages": [],
                "result": None,
            },
        )

    def _handle_chat_completions(self) -> None:
        payload = self._read_json()

        if payload.get("stream") is True:
            self.state.bump("openai:stream_rejected")
            self._send_json(
                501,
                {
                    "error": {
                        "message": "Streaming is not supported by the simulation mock",
                        "type": "invalid_request_error",
                        "code": "stream_not_supported",
                    }
                },
            )
            return

        body_text = "\n".join(_collect_strings(payload))
        record = find_record(body_text, self.state.records)
        schema = _schema_name(payload)
        tools = payload.get("tools")
        has_tools = isinstance(tools, list) and bool(tools)

        if schema == "ThinkerState":
            stage = "thinker_ms"
            counter = "openai:thinker"
            structured = _thinker_payload(record)
        elif schema == "PlannerState":
            stage = "planner_ms"
            counter = "openai:planner"
            structured = _planner_payload(record)
        elif "user_message" in body_text or "Thinker" in body_text:
            stage = "thinker_ms"
            counter = "openai:thinker"
            structured = _thinker_payload(record)
        else:
            stage = "planner_ms"
            counter = "openai:planner"
            structured = _planner_payload(record)

        self.state.bump(counter)
        self.state.sleep_stage(stage)

        if has_tools:
            tool_name = _tool_name(payload) or (
                "ThinkerState" if counter == "openai:thinker" else "PlannerState"
            )
            message: dict[str, Any] = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_simulation_mock",
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(structured),
                        },
                    }
                ],
            }
            finish_reason = "tool_calls"
        else:
            message = {
                "role": "assistant",
                "content": json.dumps(structured),
                "parsed": structured,
            }
            finish_reason = "stop"

        content_chars = len(message.get("content") or json.dumps(structured))
        self._send_json(
            200,
            {
                "id": "chatcmpl-simulation-mock",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": str(payload.get("model") or "simulation-model"),
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": max(1, len(body_text) // 4),
                    "completion_tokens": max(1, content_chars // 4),
                    "total_tokens": max(1, len(body_text) // 4)
                    + max(1, content_chars // 4),
                },
            },
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("MOCK_PORT", "8080")),
    )
    parser.add_argument(
        "--profile",
        default=os.getenv("MOCK_DELAY_PROFILE", str(DEFAULT_PROFILE_PATH)),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    profile = load_profile(args.profile)
    records = load_fixture_set(DEFAULT_FIXTURE_SET_PATH)
    state = MockState(profile, records)

    class BoundHandler(MockHandler):
        pass

    BoundHandler.state = state

    httpd = ThreadingHTTPServer(("0.0.0.0", args.port), BoundHandler)
    httpd.daemon_threads = True
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
