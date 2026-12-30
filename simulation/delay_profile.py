"""Per-stage latency profile shared by the mock and the calibration script."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

STAGES = ("embedding_ms", "rerank_ms", "planner_ms", "thinker_ms")
DEFAULT_PROFILE_PATH = (
    Path(__file__).resolve().parent / "mock" / "delay_profile.json"
)


def _normalise_stages(stages: dict[str, Any]) -> dict[str, float]:
    normalised: dict[str, float] = {}
    for stage in STAGES:
        if stage not in stages:
            raise ValueError(f"delay profile is missing stage {stage!r}")
        value = float(stages[stage])
        if value < 0:
            raise ValueError(f"delay profile stage {stage!r} must be >= 0")
        normalised[stage] = value
    return normalised


def load_profile(path: str | Path = DEFAULT_PROFILE_PATH) -> dict[str, Any]:
    """Load and validate a delay profile from ``path``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"delay profile {path} must be a JSON object")
    stages = data.get("stages") if isinstance(data.get("stages"), dict) else data
    profile: dict[str, Any] = {
        "source": str(data.get("source") or "uncalibrated"),
        "stages": _normalise_stages(stages),
    }
    if data.get("samples") is not None:
        profile["samples"] = data["samples"]
    return profile


def write_profile(
    path: str | Path,
    stages: dict[str, Any],
    source: str,
    samples: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a validated delay profile to ``path`` and return its payload."""
    profile: dict[str, Any] = {
        "source": str(source),
        "stages": _normalise_stages(stages),
    }
    if samples is not None:
        profile["samples"] = samples
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(profile, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return profile
