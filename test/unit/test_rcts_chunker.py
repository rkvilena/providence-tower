"""Unit tests for the pluggable chunker (``--chunker markdown | rcts``)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from core.chunking.markdown_chunker import MarkdownChunker
from core.chunking.rcts_chunker import RCTSChunker

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BREADCRUMB = "[Page: RCTS Probe][Section: History][Subsection: General]"
LONG_TEXT = (
    "The expedition records describe the northern road and its way stations. " * 40
)


def write_raw(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "9999__RCTS Probe.md").write_text(
        f"## History\n\n{LONG_TEXT}\n", encoding="utf-8"
    )


def make_chunker(chunker_cls, raw_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    return chunker_cls(
        input_dir=raw_dir,
        output_dir=out_dir,
        min_chars=200,
        max_chars=400,
        overlap_ratio=0.1,
    )


def test_rcts_output_keeps_headers_breadcrumb_and_sequential_ids(tmp_path):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    write_raw(raw_dir)

    output_path, chunks = make_chunker(
        RCTSChunker, raw_dir, out_dir
    ).chunk_single_file(Path("9999__RCTS Probe.md"))

    assert chunks, "rcts chunker produced no chunks"
    text = output_path.read_text(encoding="utf-8")
    headers = re.findall(r"(?m)^## Chunk (.+)$", text)
    assert headers == [f"9999-{index:04d}" for index in range(1, len(chunks) + 1)]
    for chunk in chunks:
        assert chunk["text"].startswith(f"{BREADCRUMB} ")


def test_markdown_chunker_name_is_markdown(tmp_path):
    assert MarkdownChunker(
        input_dir=tmp_path, output_dir=tmp_path
    ).chunker_name == "markdown"


def test_chunk_manifest_carries_chunker_and_params(tmp_path):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    write_raw(raw_dir)

    make_chunker(RCTSChunker, raw_dir, out_dir).chunk_all_files()

    manifest = json.loads(
        (out_dir / "chunk_manifest.json").read_text(encoding="utf-8")
    )
    entry = manifest[0]
    assert entry["chunker"] == "rcts"
    assert entry["params"] == {
        "min_chars": 200,
        "max_chars": 400,
        "overlap_ratio": 0.1,
    }


def test_markdown_cli_does_not_import_langchain(tmp_path):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    write_raw(raw_dir)
    chunk_py = PROJECT_ROOT / "core" / "chunking" / "chunk.py"
    code = (
        "import runpy, sys\n"
        f"sys.path.insert(0, r'{PROJECT_ROOT}')\n"
        "sys.argv = ['chunk.py', 'all', '--input-dir', "
        f"r'{raw_dir}', '--output-dir', r'{out_dir}', '--chunker', 'markdown']\n"
        f"runpy.run_path(r'{chunk_py}', run_name='__main__')\n"
        "print('LANGCHAIN_IMPORTED', 'langchain_text_splitters' in sys.modules)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )

    assert result.returncode == 0, result.stderr[-1000:]
    assert "LANGCHAIN_IMPORTED False" in result.stdout
