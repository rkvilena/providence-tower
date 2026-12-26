---
spec: c4-readme/1
---
# C4 Model

Legend: person_* person · system_* system in scope · ext_* external system · container_* container · component_<container>_* component · → intent (tech)

- `person_*` — person or role that uses or operates the system.
- `system_*` — the one software system in scope.
- `ext_*` — an external software system or dependency.
- `container_*` — a deployable/runnable unit, datastore, queue, or scheduled job.
- `component_<container>_*` — a group of related code inside one container. `components/<key>.md` maps to `container_<key>`.
- IDs are lowercase snake_case and stable. Never reuse a removed ID for a different thing.
- Reference upper-level elements by ID; never redefine them in a lower-level doc.
- `Evidence` is a relative path or `path#symbol`; separate multiple entries with `;`. Use `?` only when listed under `Unknowns`.
- `status: current` describes verified reality at `verified_at`. `status: draft` describes an approved plan that is not built yet.
- Current docs never describe unbuilt behavior. A change delta becomes current only after proof passes.
- Keep one diagram readable at a glance. Split crowded views into extra Mermaid blocks rather than cramming elements.
- Level 3 docs are optional: write them for containers with meaningful internals, not for thin wrappers or infrastructure. L4 is the code itself.

Templates: `~/.config/opencode/fantine/templates/c4-*.md`. Structural check: `python "$HOME/.config/opencode/fantine/check.py"`.

## Provenance

This `docs/c4/` directory is a manually refreshed snapshot of the C4 model, committed for GitHub visibility. The source of truth is `.opencode/c4/`; edit the model there, and the Fantine gate does not check or sync this copy.

## Views

- [C1 Context](context.md)
- [C2 Containers](containers.md)
- [API Service — C3 Components](components/api.md)
- [Corpus Preparation CLIs — C3 Components](components/corpus_cli.md)
- [Benchmark & Evaluation Harness — C3 Components](components/benchmark_harness.md)
