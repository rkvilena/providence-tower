"""Opt-in live-provider latency calibration for the simulation delay profile.

Keeps volume low: defaults to three fixture queries and rejects more than five.
Importing this module has no side effects (no credential reads, no network).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

if __package__ is None or __package__ == "":
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

DEFAULT_QUERIES = 3
MAX_QUERIES = 5
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "simulation_results" / "delay_profile.json"
REQUIRED_CREDENTIALS = (
    "OPENAI_API_KEY",
    "CLOUDFLARE_ACCOUNT_ID",
    "CLOUDFLARE_AUTH_TOKEN",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--queries",
        type=int,
        default=DEFAULT_QUERIES,
        help=f"Number of fixture queries to measure (max {MAX_QUERIES})",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Repeats per fixture query per stage",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Destination path for the generated delay profile",
    )
    return parser


def _timed(callable_fn) -> tuple[Any, float]:
    started = time.perf_counter()
    result = callable_fn()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return result, round(elapsed_ms, 3)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.queries < 1:
        print("ERROR: --queries must be at least 1", file=sys.stderr)
        return 2
    if args.queries > MAX_QUERIES:
        print(
            f"ERROR: --queries {args.queries} exceeds the low-volume cap {MAX_QUERIES}",
            file=sys.stderr,
        )
        return 2
    if args.repeats < 1:
        print("ERROR: --repeats must be at least 1", file=sys.stderr)
        return 2

    # Load application settings (and core/.env) only after the guard point.
    from core.env import settings

    missing = [
        name
        for name in REQUIRED_CREDENTIALS
        if not str(getattr(settings, name) or "").strip()
    ]
    if missing:
        print(
            "ERROR: calibration requires provider credentials; set "
            + ", ".join(missing),
            file=sys.stderr,
        )
        return 1

    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI

    from core.inference.cloudflare_workers_ai import CloudflareWorkersAIClient
    from core.rag.prompt import PLANNER_PROMPT, THINKER_PROMPT
    from core.rag.schema import PlannerState, ThinkerState
    from simulation.delay_profile import write_profile
    from simulation.fixtures.loader import load_fixture_set

    records = load_fixture_set()[: args.queries]
    cloudflare = CloudflareWorkersAIClient()

    planner_llm = ChatOpenAI(
        model=settings.PLANNER_MODEL,
        api_key=settings.OPENAI_API_KEY,
        base_url=settings.OPENAI_BASE_URL or None,
        temperature=0,
    ).with_structured_output(PlannerState)
    thinker_llm = ChatOpenAI(
        model=settings.THINKER_MODEL,
        api_key=settings.OPENAI_API_KEY,
        base_url=settings.OPENAI_BASE_URL or None,
        temperature=0,
    ).with_structured_output(ThinkerState)

    samples: dict[str, list[float]] = {
        "embedding_ms": [],
        "rerank_ms": [],
        "planner_ms": [],
        "thinker_ms": [],
    }

    for record in records:
        planned_query = record["planned_queries"][0]
        chunk_texts = [chunk["text"] for chunk in record["chunks"]]
        chunk_ids = [chunk["chunk_id"] for chunk in record["chunks"]]
        planner_messages = [
            SystemMessage(content=PLANNER_PROMPT),
            HumanMessage(
                content=json.dumps(
                    {"user_query": record["user_query"], "history": []}
                )
            ),
        ]
        thinker_messages = [
            SystemMessage(content=THINKER_PROMPT),
            HumanMessage(
                content=json.dumps(
                    {
                        "user_message": record["user_query"],
                        "resolved_question": planned_query,
                        "conversation_history": [],
                        "chunks": [
                            {"chunk_id": chunk_id, "text": "fixture"}
                            for chunk_id in chunk_ids
                        ],
                    }
                )
            ),
        ]
        for _ in range(args.repeats):
            _, elapsed = _timed(
                lambda query=planned_query: cloudflare.embed_query(query)
            )
            samples["embedding_ms"].append(elapsed)

            _, elapsed = _timed(
                lambda query=planned_query, texts=chunk_texts: cloudflare.rerank(
                    query, texts
                )
            )
            samples["rerank_ms"].append(elapsed)

            _, elapsed = _timed(
                lambda messages=planner_messages: planner_llm.invoke(messages)
            )
            samples["planner_ms"].append(elapsed)

            _, elapsed = _timed(
                lambda messages=thinker_messages: thinker_llm.invoke(messages)
            )
            samples["thinker_ms"].append(elapsed)

    stages = {
        stage: round(statistics.median(values), 3)
        for stage, values in samples.items()
    }
    output_path = Path(args.output)
    write_profile(output_path, stages, source="measured", samples=samples)
    print(
        json.dumps(
            {
                "output": str(output_path),
                "source": "measured",
                "stages": stages,
                "queries": len(records),
                "repeats": args.repeats,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
