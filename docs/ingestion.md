# Ingestion Module Documentation

> Canonical command list: [commands.md](commands.md).

## Overview
The ingestion module (`core/ingestion/`) fetches pages from a MediaWiki API (such as the Ys Wiki on Fandom) and writes each page as raw markdown for the chunking stage. It records the outcome of every attempted page in an output-directory manifest.

## Module Structure

### Files:
- `ingest.py` — CLI entry point for full-wiki and single-page ingestion
- `mediawiki_ingestor.py` — `MediaWikiAPIClient`, `WikiIngestor`, and the module-level `html_to_markdown` converter
- `__init__.py` — Package initialization

## Purpose

The ingestion module:

1. **Discovers pages**: Lists pages in a MediaWiki namespace and resolves redirects to target pages
2. **Fetches rendered HTML**: Downloads each page's rendered HTML through the MediaWiki API
3. **Converts to markdown**: Converts HTML to raw markdown files and records a manifest

## Process Flow

### 1. API Client Initialization
```python
client = MediaWikiAPIClient(api_url="https://yswiki.com/api.php")
```

`MediaWikiAPIClient` also accepts optional keyword settings for request timeout, request interval, retry count, batch size, and user agent.

### 2. Page Discovery and Redirect Resolution
```python
# Fetch all pages in namespace 0, including redirects
pages = client.fetch_all_pages(namespace=0)
# Returns: [WikiPage(page_id=123, title="Adol Christin", is_redirect=False), ...]

# Build the clean page index with redirects resolved to targets
clean_pages = client.build_clean_page_index(namespace=0)
# Returns sorted [(page_id, title), ...] with redirect targets included once
```

`build_clean_page_index` separates redirect pages, resolves their destinations with `resolve_redirect_targets` (MediaWiki `redirects` API), maps target titles to page IDs with `resolve_titles_to_ids`, and deduplicates the resulting `(page_id, title)` pairs. Multi-hop redirects are resolved by the MediaWiki API.

### 3. Page Fetching
```python
title, html = client.fetch_page_html(page_id)
```

`fetch_page_html(page_id)` returns the resolved page title and rendered HTML.

### 4. Redirect Content Detection
```python
if _has_redirect_phrase(html):
    # Skip writing a file; record status in manifest
    status = "skipped_redirect_phrase"
```

Pages whose HTML still contains a redirect phrase ("redirect to:") are skipped and logged in the manifest with `status: "skipped_redirect_phrase"`.

### 5. HTML to Markdown Conversion
```python
markdown = html_to_markdown(
    html,
    heading_style="ATX",
    bullets="-",
    strip=["script", "style"],
)
```

`html_to_markdown` is the module-level markdownify converter imported by `mediawiki_ingestor.py`. It strips script and style content and produces ATX headings.

### 6. Output Generation

Each successful page is written as a raw markdown file named `<page_id>__<slug>.md` in the output directory (for example `123__Adol_Christin.md`). After the run, `WikiIngestor.run` writes `manifest.json` to the output directory. The manifest is a JSON list with one object per attempted page:

- `page_id` — MediaWiki page ID
- `title` — page title returned by `fetch_page_html` (or the discovered title on error)
- `source_title` — title from the clean page index (present on `ok` and `skipped_redirect_phrase` entries)
- `output_file` — path of the written markdown file, or `null` when nothing was written
- `source_url` — page URL built from `base_wiki_url` as `?curid=<page_id>`, or `null` if no base URL was configured
- `status` — `ok`, `skipped_redirect_phrase`, or `error`
- `error` — error message string on `error` entries only

`WikiIngestor.run` returns a summary dictionary with `total`, `success`, `skipped`, `failed`, and `manifest_path`. A per-page exception is captured in the manifest with `status: "error"` and does not stop the rest of the run.

## Programmatic Usage

```python
from pathlib import Path
from core.ingestion.mediawiki_ingestor import MediaWikiAPIClient, WikiIngestor

client = MediaWikiAPIClient(api_url="https://yswiki.com/api.php")
ingestor = WikiIngestor(
    client=client,
    output_dir=Path("./data/raw_markdown"),
    base_wiki_url="https://yswiki.com/wiki",
)
summary = ingestor.run(namespace=0, limit=None)
```

`WikiIngestor(client=..., output_dir=..., *, base_wiki_url=None)` with `run(namespace=0, limit=None) -> dict`. `limit` caps the number of discovered pages processed.

## Key Features

- **Rate Limiting**: Polite API pacing with a configurable request interval
- **Error Handling**: Retries with exponential backoff for API requests and per-page error capture
- **Redirect Handling**: Two-phase redirect resolution (index resolution plus HTML redirect-phrase detection)
- **Batch Processing**: Paginated page listing and batched redirect/title lookups

## Usage Examples

### CLI Ingestion:
```bash
uv run python -m core.ingestion.ingest \
  --api-url https://yswiki.com/api.php \
  --output-dir ./data/raw_markdown \
  --namespace 0
```

Options include `--limit N` for a capped run, `--title "Page title"` for single-page mode, `--base-wiki-url` for manifest source links (inferred from `--api-url` when omitted), and request settings such as `--request-interval`, `--timeout`, `--max-retries`, and `--batch-size`.

## Integration with RAG System

The raw markdown files feed the corpus pipeline:

1. **Chunking**: Markdown files in the output directory are split into breadcrumbed chunks (`core.chunking.chunk`)
2. **Embedding**: Chunks are vectorized locally and exported as JSONL artifacts plus a manifest
3. **Seeding**: Artifacts are reconciled into the vector store (Redis Stack or Upstash Vector)
4. **Retrieval**: The Fetcher searches the store for relevant chunks
