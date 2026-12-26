---
spec: c4/1
level: 3
status: current
verified_at: 9829fdb
container: container_benchmark_harness
---
# Benchmark & Evaluation Harness — C3 Components

Legend: person_* person · system_* system in scope · ext_* external system · container_* container · component_<container>_* component · → intent (tech)

```mermaid
flowchart TD
    %% C4 via flowchart — rules: ~/.config/opencode/fantine/diagram-style.md
    classDef person fill:#08427b,stroke:#052e56,color:#ffffff
    classDef system fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef container fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef component fill:#85bbf0,stroke:#5d82a8,color:#000000
    classDef extSystem fill:#999999,stroke:#6b6b6b,color:#ffffff

    subgraph container_benchmark_harness_scope ["Benchmark & Evaluation Harness [Container]"]
        direction LR
        component_benchmark_harness_dataset["GOLDEN DATASET & SYNC<br/>[Component: Python, JSON]<br/>---<br/>Reconciled questions and generated JSONL"]:::component
        component_benchmark_harness_runner["BENCHMARK RUNNER<br/>[Component: Python, RagService]<br/>---<br/>Gates on preflight, runs questions, computes metrics, writes results"]:::component
        component_benchmark_harness_preflight["PREFLIGHT CHECK<br/>[Component: Python, vector store]<br/>---<br/>Blocks runs when expected chunk IDs are missing"]:::component
        component_benchmark_harness_evaluator["ANSWER-CHECK EVALUATOR<br/>[Component: Python, regex]<br/>---<br/>Deterministic any_of/all_of review checks"]:::component
        component_benchmark_harness_reporting["REPORTING & COMPARISON<br/>[Component: Python, Markdown]<br/>---<br/>Renders report.md and diffs two runs"]:::component
        component_benchmark_harness_checks["UNIT TESTS & MANUAL CHECKS<br/>[Component: pytest]<br/>---<br/>Fast fakes plus one manual embedding check"]:::component
    end
    style container_benchmark_harness_scope fill:none,stroke:#666666,stroke-dasharray: 5 5

    container_api["API SERVICE<br/>[Container: Python 3.11, FastAPI, LangGraph]<br/>---<br/>Serves HTTP/SSE routes and runs the RAG graph in-process"]:::container
    ext_cloudflare["CLOUDFLARE WORKERS AI<br/>[External System]<br/>---<br/>Query embeddings and reranking"]:::extSystem

    component_benchmark_harness_runner -->|"Loads selected golden questions<br/>[JSONL]"| component_benchmark_harness_dataset
    component_benchmark_harness_runner -->|"Preflights selected expected IDs<br/>[Python call]"| component_benchmark_harness_preflight
    component_benchmark_harness_preflight -->|"Reads expected chunk IDs<br/>[JSONL]"| component_benchmark_harness_dataset
    component_benchmark_harness_preflight -->|"Checks chunk IDs via vector-store adapters<br/>[Python call]"| container_api
    component_benchmark_harness_runner -->|"Drives RagService.run_rag in-process<br/>[Python call]"| container_api
    component_benchmark_harness_runner -->|"Renders report from saved results<br/>[Python call]"| component_benchmark_harness_reporting
    component_benchmark_harness_evaluator -->|"Reads reviewed answer_checks<br/>[JSONL]"| component_benchmark_harness_dataset
    component_benchmark_harness_evaluator -->|"Refreshes report after evaluation<br/>[Python call]"| component_benchmark_harness_reporting
    component_benchmark_harness_checks -->|"Exercises RAG and adapter components with fakes<br/>[pytest]"| container_api
    component_benchmark_harness_checks -->|"Manual BGE embedding-space compatibility check<br/>[HTTPS/REST]"| ext_cloudflare
```
## Elements

| ID | Name | Type | Responsibility | Evidence |
|----|------|------|----------------|----------|
| component_benchmark_harness_dataset | Golden Dataset & Sync | Component | Holds the reviewed questions in readable JSON with reconciled expected chunk IDs, generates the checked-in JSONL, and validates freshness; the preflight verifies its expected IDs before runs | test/GOLDEN-DATASET.json; test/GOLDEN-DATASET.jsonl; test/sync_golden_dataset.py#load_records |
| component_benchmark_harness_runner | Benchmark Runner | Component | Selects questions, gates runs on the expected-ID preflight, runs them through RagService, computes retrieval metrics, and writes raw results and summary | test/benchmark_runner.py#main; test/benchmark_runner.py#compute_retrieval_metrics; test/benchmark_schemas.py#summarize; test/run_benchmark.py#main |
| component_benchmark_harness_preflight | Preflight Check | Component | Verifies every expected chunk ID exists in the configured vector store and blocks the run before any question when IDs are missing | test/benchmark_preflight.py#find_missing; test/benchmark_preflight.py#main; test/unit/test_benchmark_preflight.py |
| component_benchmark_harness_evaluator | Answer-Check Evaluator | Component | Matches answers against reviewed any_of/all_of checks and writes quality results and summary | test/benchmark_evaluator.py#evaluate_answer |
| component_benchmark_harness_reporting | Reporting & Comparison | Component | Renders the Markdown report for a run and compares a baseline against a candidate | test/benchmark_report.py#generate_report; test/benchmark_compare.py#main |
| component_benchmark_harness_checks | Unit Tests & Manual Checks | Component | Fast pytest checks with fakes plus one optional manual BGE embedding compatibility check | test/unit; test/manual_bge_compatibility.py#main |

## Relationships

| From | To | Intent | Tech |
|------|----|--------|------|
| component_benchmark_harness_runner | component_benchmark_harness_dataset | Loads selected golden questions | JSONL |
| component_benchmark_harness_runner | component_benchmark_harness_preflight | Runs expected-ID preflight before questions | Python call |
| component_benchmark_harness_preflight | component_benchmark_harness_dataset | Reads expected chunk IDs | JSONL |
| component_benchmark_harness_preflight | container_api | Checks chunk IDs through vector-store adapters | Python call |
| component_benchmark_harness_runner | container_api | Drives RagService.run_rag in-process | Python call |
| component_benchmark_harness_runner | component_benchmark_harness_reporting | Renders report from saved results | Python call |
| component_benchmark_harness_evaluator | component_benchmark_harness_dataset | Reads reviewed answer_checks | JSONL |
| component_benchmark_harness_evaluator | component_benchmark_harness_reporting | Refreshes report after evaluation | Python call |
| component_benchmark_harness_checks | container_api | Exercises RAG and adapter components with fakes | pytest |
| component_benchmark_harness_checks | ext_cloudflare | Manual BGE embedding-space compatibility check | HTTPS/REST |
