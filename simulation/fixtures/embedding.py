"""Deterministic 384-dimension embeddings for the simulation fixture corpus.

Stdlib only: hashed bag-of-words vectors seeded by SHA-256, plus a helper to
build a unit vector at an exact cosine similarity from a base vector.
"""

from __future__ import annotations

import hashlib
import math
import re

EMBEDDING_DIMENSIONS = 384

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return [0.0] * len(vector)
    return [value / norm for value in vector]


def _hash_unit_vector(key: str, dimensions: int = EMBEDDING_DIMENSIONS) -> list[float]:
    raw_values: list[float] = []
    counter = 0
    while len(raw_values) < dimensions:
        digest = hashlib.sha256(f"{key}:{counter}".encode()).digest()
        for offset in range(0, len(digest), 4):
            if len(raw_values) >= dimensions:
                break
            chunk = int.from_bytes(digest[offset : offset + 4], "big")
            raw_values.append(chunk / 2**32 * 2.0 - 1.0)
        counter += 1
    return _normalise(raw_values)


def embed_text(text: str) -> list[float]:
    """Return an L2-normalised hashed bag-of-words vector for ``text``."""
    tokens = _TOKEN_PATTERN.findall(str(text).lower())
    if not tokens:
        tokens = [str(text).lower().strip() or "empty"]

    vector = [0.0] * EMBEDDING_DIMENSIONS
    for token in tokens:
        digest = hashlib.sha256(token.encode()).digest()
        for offset in range(0, len(digest), 4):
            raw = int.from_bytes(digest[offset : offset + 4], "big")
            index = raw % EMBEDDING_DIMENSIONS
            sign = 1.0 if (raw >> 31) == 0 else -1.0
            vector[index] += sign

    if all(value == 0.0 for value in vector):
        return _hash_unit_vector(f"empty:{text}")
    return _normalise(vector)


def blend_vector(base: list[float], similarity: float, key: str) -> list[float]:
    """Return a unit vector at exactly ``similarity`` cosine similarity to ``base``."""
    unit_base = _normalise([float(value) for value in base])
    random_direction = _hash_unit_vector(key, len(unit_base))

    projection = sum(
        base_value * direction_value
        for base_value, direction_value in zip(unit_base, random_direction, strict=True)
    )
    orthogonal = [
        direction_value - projection * base_value
        for base_value, direction_value in zip(
            unit_base, random_direction, strict=True
        )
    ]
    if math.sqrt(sum(value * value for value in orthogonal)) < 1e-9:
        # Degenerate case: pick the next deterministic direction orthogonal to base.
        for shift in range(1, 16):
            candidate = _hash_unit_vector(f"{key}:{shift}", len(unit_base))
            dot = sum(
                base_value * direction_value
                for base_value, direction_value in zip(
                    unit_base, candidate, strict=True
                )
            )
            orthogonal = [
                direction_value - dot * base_value
                for base_value, direction_value in zip(
                    unit_base, candidate, strict=True
                )
            ]
            if math.sqrt(sum(value * value for value in orthogonal)) >= 1e-9:
                break

    unit_orthogonal = _normalise(orthogonal)
    clamped = max(-1.0, min(1.0, float(similarity)))
    scale = math.sqrt(max(0.0, 1.0 - clamped * clamped))
    blended = [
        clamped * base_value + scale * orthogonal_value
        for base_value, orthogonal_value in zip(
            unit_base, unit_orthogonal, strict=True
        )
    ]
    return _normalise(blended)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Return cosine similarity between two vectors."""
    if len(a) != len(b):
        raise ValueError(f"vector dimension mismatch: {len(a)} != {len(b)}")
    norm_a = math.sqrt(sum(float(value) ** 2 for value in a))
    norm_b = math.sqrt(sum(float(value) ** 2 for value in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b, strict=True))
    return dot / (norm_a * norm_b)
