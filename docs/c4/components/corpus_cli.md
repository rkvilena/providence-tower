---
spec: c4/1
level: 3
status: current
verified_at: 9829fdb
container: container_corpus_cli
---
# Corpus Preparation CLIs — C3 Components

Legend: person_* person · system_* system in scope · ext_* external system · container_* container · component_<container>_* component · → intent (tech)

```mermaid
flowchart TD
    %% C4 via flowchart (rules: ~/.config/opencode/fantine/diagram-style.md)
    classDef person fill:#08427b,stroke:#052e56,color:#ffffff
    classDef system fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef container fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef component fill:#85bbf0,stroke:#5d82a8,color:#000000
    classDef extSystem fill:#999999,stroke:#6b6b6b,color:#ffffff

    subgraph container_corpus_cli_scope ["Corpus Preparation CLIs [Container]"]
        direction LR
        component_corpus_cli_ingestor["MEDIAWIKI INGESTOR<br/>[Component: Python, requests]<br/>---<br/>Fetches pages, resolves redirects, converts HTML"]:::component
        component_corpus_cli_chunker["CHUNKER<br/>[Component: Python, markdown or RCTS]<br/>---<br/>Splits markdown into breadcrumbed chunks"]:::component
        component_corpus_cli_embedder["LOCAL EMBEDDER<br/>[Component: sentence-transformers, BGE-small]<br/>---<br/>Exports JSONL parts + manifest (CPU or CUDA)"]:::component
        component_corpus_cli_seeder["EMBEDDING SEEDER<br/>[Component: Python, vector store factory]<br/>---<br/>Reconciles artifacts into the vector store"]:::component
    end
    style container_corpus_cli_scope fill:none,stroke:#666666,stroke-dasharray: 5 5

    ext_yswiki["YS WIKI<br/>[External System]<br/>---<br/>MediaWiki source pages"]:::extSystem
    ext_upstash_vector["UPSTASH VECTOR<br/>[External System]<br/>---<br/>Hosted vector index"]:::extSystem
    ext_redis_stack["REDIS STACK<br/>[External System]<br/>---<br/>Local vector index"]:::extSystem

    component_corpus_cli_ingestor -->|"Fetches pages and redirects<br/>[MediaWiki API/HTTPS]"| ext_yswiki
    component_corpus_cli_ingestor -->|"Writes raw markdown for chunking<br/>[Local files (data/raw_markdown)]"| component_corpus_cli_chunker
    component_corpus_cli_chunker -->|"Writes chunked markdown for embedding<br/>[Local files (data/chunked_md)]"| component_corpus_cli_embedder
    component_corpus_cli_embedder -->|"Exports JSONL parts and manifest<br/>[Local files (data/embed_artifacts)]"| component_corpus_cli_seeder
    component_corpus_cli_seeder -->|"Reconcile: upserts, deletes orphans<br/>[HTTPS/REST]"| ext_upstash_vector
    component_corpus_cli_seeder -->|"Reconcile: upserts, deletes orphans<br/>[Redis protocol]"| ext_redis_stack
```

## Elements

| ID | Name | Type | Responsibility | Evidence |
|----|------|------|----------------|----------|
| component_corpus_cli_ingestor | MediaWiki Ingestor | Component | Discovers wiki pages, resolves redirects, converts HTML to markdown, writes raw files and manifest | core/ingestion/mediawiki_ingestor.py#WikiIngestor; core/ingestion/ingest.py |
| component_corpus_cli_chunker | Markdown / RCTS Chunker | Component | Splits raw markdown into breadcrumbed, size-bounded chunks with filtering; pluggable `markdown` or RCTS (RecursiveCharacterTextSplitter) strategy emitting the same `chunked_md` format | core/chunking/markdown_chunker.py#MarkdownChunker; core/chunking/rcts_chunker.py#RCTSChunker; core/chunking/chunk.py |
| component_corpus_cli_embedder | Local Embedder | Component | Runs the shared BGE-small embedding service (CPU or CUDA) and always exports JSONL parts + a manifest carrying lineage (model, dim, chunker config, source commit) and a per-row `content_hash`; never writes the store | core/embedding/embedding_service.py#EmbeddingService; core/embedding/embed.py; core/embedding/lineage.py |
| component_corpus_cli_seeder | Embedding Seeder | Component | Reconciles exported artifacts into the configured vector store: verifies the index dim (fail loudly), upserts only new/changed rows by `content_hash`, deletes orphans via enumeration | core/embedding/seed_embeddings.py#seed; core/embedding/lineage.py |

## Relationships

| From | To | Intent | Tech |
|------|----|--------|------|
| component_corpus_cli_ingestor | ext_yswiki | Fetches pages and redirects | MediaWiki API/HTTPS |
| component_corpus_cli_ingestor | component_corpus_cli_chunker | Writes raw markdown for chunking | Local files (data/raw_markdown) |
| component_corpus_cli_chunker | component_corpus_cli_embedder | Writes chunked markdown for embedding | Local files (data/chunked_md) |
| component_corpus_cli_embedder | component_corpus_cli_seeder | Exports JSONL parts and manifest | Local files (data/embed_artifacts) |
| component_corpus_cli_seeder | ext_upstash_vector | Reconcile: upserts, deletes orphans | HTTPS/REST |
| component_corpus_cli_seeder | ext_redis_stack | Reconcile: upserts, deletes orphans | Redis protocol |
