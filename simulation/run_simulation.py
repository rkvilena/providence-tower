"""One-command local RAG simulation lifecycle: build, seed, k6, artifacts, down."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPOSE_PATH = Path(__file__).resolve().parent / "docker-compose.yml"
FIXTURE_SET_PATH = Path(__file__).resolve().parent / "fixtures" / "fixture_set.json"
DEFAULT_DELAY_PROFILE = Path(__file__).resolve().parent / "mock" / "delay_profile.json"
K6_SCRIPT = Path(__file__).resolve().parent / "k6" / "baseline.js"
REDIS_HOST = "127.0.0.1"
REDIS_PORT = 16379
API_HEALTH_URL = "http://127.0.0.1:18080/health"
MOCK_HEALTH_URL = "http://127.0.0.1:18081/healthz"
MOCK_STATS_URL = "http://127.0.0.1:18081/__stats"
MOCK_CONTAINER_PROFILE_PATH = "/app/simulation/mock/delay_profile.json"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.delay_profile import load_profile  # noqa: E402

_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _compose_command(*args: str) -> list[str]:
    return [
        "docker",
        "compose",
        "-f",
        str(COMPOSE_PATH),
        *args,
    ]


def _run_command(
    command: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
    capture: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=capture,
        text=True,
        check=False,
        timeout=timeout,
    )


def preflight() -> str | None:
    if shutil.which("docker") is None:
        return "docker is not on PATH"
    if shutil.which("k6") is None:
        return "k6 is not on PATH"
    compose_version = _run_command(["docker", "compose", "version"], timeout=60)
    if compose_version.returncode != 0:
        detail = (compose_version.stdout + compose_version.stderr).strip()
        return f"docker compose is not available: {detail}"
    return None


def get_json(url: str, timeout: float = 5.0) -> Any:
    with _LOCAL_OPENER.open(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_for_redis(
    host: str = REDIS_HOST,
    port: int = REDIS_PORT,
    timeout: float = 60.0,
) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=2.0) as sock:
                sock.sendall(b"*1\r\n$4\r\nPING\r\n")
                reply = sock.recv(64)
                if b"PONG" in reply:
                    return True
        except OSError:
            pass
        time.sleep(0.3)
    return False


def wait_for_json(
    url: str,
    predicate: Callable[[Any], bool],
    timeout: float = 120.0,
) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            payload = get_json(url, timeout=3.0)
            if predicate(payload):
                return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


def seed_corpus() -> dict[str, Any]:
    env = dict(os.environ)
    env.update(
        {
            "VECTOR_STORE_PROVIDER": "redis_stack",
            "REDIS_HOST": REDIS_HOST,
            "REDIS_PORT": str(REDIS_PORT),
            "REDIS_DB": "0",
        }
    )
    env.pop("REDIS_PASSWORD", None)
    result = _run_command(
        [
            sys.executable,
            str(PROJECT_ROOT / "simulation" / "seed_corpus.py"),
            "--fixture-set",
            str(FIXTURE_SET_PATH),
        ],
        env=env,
        timeout=180,
    )
    if result.returncode != 0:
        detail = (result.stdout + result.stderr).strip()
        raise RuntimeError(f"corpus seed failed (exit {result.returncode}): {detail}")

    summary: dict[str, Any] = {}
    for line in reversed(result.stdout.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            summary = parsed
            break
    if not summary:
        raise RuntimeError(f"corpus seed produced no summary: {result.stdout}")
    return summary


def get_api_image_id() -> str:
    container = _run_command(_compose_command("ps", "-q", "api"), timeout=60)
    container_id = container.stdout.strip().splitlines()
    if container.returncode != 0 or not container_id:
        return ""
    inspect = _run_command(
        ["docker", "inspect", "--format", "{{.Image}}", container_id[0]],
        timeout=60,
    )
    if inspect.returncode != 0:
        return ""
    return inspect.stdout.strip()


def apply_delay_profile(profile_path: Path) -> None:
    container = _run_command(_compose_command("ps", "-q", "inference-mock"), timeout=60)
    container_ids = container.stdout.strip().splitlines()
    if container.returncode != 0 or not container_ids:
        raise RuntimeError("inference-mock container is not available for profile copy")
    container_id = container_ids[0]
    copy_result = _run_command(
        [
            "docker",
            "cp",
            str(profile_path),
            f"{container_id}:{MOCK_CONTAINER_PROFILE_PATH}",
        ],
        timeout=60,
    )
    if copy_result.returncode != 0:
        detail = (copy_result.stdout + copy_result.stderr).strip()
        raise RuntimeError(f"could not copy delay profile into mock: {detail}")
    restart_result = _run_command(
        ["docker", "restart", container_id],
        timeout=120,
    )
    if restart_result.returncode != 0:
        detail = (restart_result.stdout + restart_result.stderr).strip()
        raise RuntimeError(f"could not restart inference mock: {detail}")


def write_artifacts(
    results_dir: Path,
    *,
    run_id: str,
    vus: int,
    duration: str,
    seeded_chunks: int,
    api_image_id: str,
    stage_timings_ms: dict[str, float],
    delay_profile: dict[str, Any],
    exit_code: int,
    error: str | None,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    try:
        stats = get_json(MOCK_STATS_URL, timeout=3.0)
    except Exception:
        stats = {"counts": {}, "error": "mock stats unavailable"}

    (results_dir / "inference-mock-stats.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    run_metadata = {
        "run_id": run_id,
        "vus": vus,
        "duration": duration,
        "seeded_chunks": seeded_chunks,
        "api_image_id": api_image_id,
        "stage_timings_ms": stage_timings_ms,
        "delay_profile": {
            "source": delay_profile.get("source", "uncalibrated"),
            "stages": delay_profile.get("stages", {}),
        },
        "exit_code": exit_code,
        "error": error,
    }
    (results_dir / "run.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id",
        default=datetime.now(UTC).strftime("sim-%Y%m%dT%H%M%SZ"),
    )
    parser.add_argument("--vus", type=int, default=2)
    parser.add_argument("--duration", default="10s")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--delay-profile", default=None)
    parser.add_argument("--keep", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.results_dir:
        results_dir = Path(args.results_dir)
        if not results_dir.is_absolute():
            results_dir = PROJECT_ROOT / results_dir
    else:
        results_dir = PROJECT_ROOT / "data" / "simulation_results" / args.run_id
    results_dir = results_dir.resolve()

    profile_path = (
        Path(args.delay_profile).resolve()
        if args.delay_profile
        else DEFAULT_DELAY_PROFILE
    )
    if not profile_path.is_file():
        print(f"ERROR: delay profile {profile_path} does not exist", file=sys.stderr)
        return 1
    delay_profile = load_profile(profile_path)

    problem = preflight()
    if problem:
        print(f"ERROR: {problem}", file=sys.stderr)
        return 1

    results_dir.mkdir(parents=True, exist_ok=True)
    exit_code = 0
    error: str | None = None
    seeded_chunks = 0
    api_image_id = ""
    stage_timings_ms: dict[str, float] = {}
    started_at = time.perf_counter()

    try:
        stage_start = time.perf_counter()
        up_result = _run_command(
            _compose_command("up", "-d", "--build"),
            timeout=900,
        )
        stage_timings_ms["up"] = round((time.perf_counter() - stage_start) * 1000, 2)
        if up_result.returncode != 0:
            detail = (up_result.stdout + up_result.stderr).strip()
            raise RuntimeError(f"compose up failed (exit {up_result.returncode}): {detail}")

        if args.delay_profile:
            apply_delay_profile(profile_path)

        if not wait_for_redis(timeout=90.0):
            raise RuntimeError("Redis on 127.0.0.1:16379 did not answer PING")

        stage_start = time.perf_counter()
        seed_summary = seed_corpus()
        stage_timings_ms["seed"] = round((time.perf_counter() - stage_start) * 1000, 2)
        seeded_chunks = int(seed_summary.get("upserted", seed_summary.get("chunks", 0)))

        api_image_id = get_api_image_id()

        if not wait_for_json(
            API_HEALTH_URL,
            lambda payload: isinstance(payload, dict)
            and payload.get("status") == "ok"
            and payload.get("redis_reachable") is True,
            timeout=120.0,
        ):
            raise RuntimeError("API /health did not report status ok with redis_reachable true")

        if not wait_for_json(
            MOCK_HEALTH_URL,
            lambda payload: isinstance(payload, dict) and payload.get("status") == "ok",
            timeout=60.0,
        ):
            raise RuntimeError("inference mock /healthz did not report status ok")

        k6_env = dict(os.environ)
        k6_env.update(
            {
                "SIM_BASE_URL": "http://127.0.0.1:18080",
                "SIM_VUS": str(args.vus),
                "SIM_DURATION": args.duration,
                "SIM_RESULTS_DIR": str(results_dir),
            }
        )
        stage_start = time.perf_counter()
        k6_result = _run_command(
            ["k6", "run", str(K6_SCRIPT)],
            env=k6_env,
            timeout=600,
        )
        stage_timings_ms["k6"] = round((time.perf_counter() - stage_start) * 1000, 2)
        if k6_result.stdout:
            sys.stdout.write(k6_result.stdout)
        if k6_result.stderr:
            sys.stderr.write(k6_result.stderr)
        if k6_result.returncode != 0:
            raise RuntimeError(f"k6 exited with code {k6_result.returncode}")
    except KeyboardInterrupt:
        exit_code = 130
        error = "interrupted"
        print("ERROR: simulation interrupted", file=sys.stderr)
    except Exception as exc:
        exit_code = 1
        error = str(exc)
        print(f"ERROR: {error}", file=sys.stderr)
    finally:
        stage_timings_ms["total"] = round((time.perf_counter() - started_at) * 1000, 2)
        try:
            write_artifacts(
                results_dir,
                run_id=args.run_id,
                vus=args.vus,
                duration=args.duration,
                seeded_chunks=seeded_chunks,
                api_image_id=api_image_id,
                stage_timings_ms=stage_timings_ms,
                delay_profile=delay_profile,
                exit_code=exit_code,
                error=error,
            )
        except Exception as artifact_error:
            print(f"WARNING: could not write run artifacts: {artifact_error}", file=sys.stderr)

        if not args.keep:
            teardown_start = time.perf_counter()
            down_result = _run_command(
                _compose_command("down", "--volumes", "--remove-orphans"),
                timeout=300,
            )
            stage_timings_ms["teardown"] = round(
                (time.perf_counter() - teardown_start) * 1000, 2
            )
            if down_result.returncode != 0:
                detail = (down_result.stdout + down_result.stderr).strip()
                print(f"WARNING: compose down failed: {detail}", file=sys.stderr)
                if exit_code == 0:
                    exit_code = 1

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
