# System architecture docs

All architecture docs for the admissions call analyser (Person A's side) in one place, in reading order. Every doc follows the same three parts from [TEMPLATE.md](TEMPLATE.md): (1) architecture diagram, (2) how it was built, (3) what it does at runtime.

| # | Doc | What it covers |
|---|---|---|
| 0 | [System overview](00-system-overview.md) | One-page diagram of how everything fits together |
| 1 | [Shared contracts](01-contracts.md) | JSON schemas, transcript format, result envelope |
| 2 | [Ports (adapter layer)](02-ports.md) | Interfaces for LLM, STT, vector store, queue and others; fakes and fault injection |
| 3 | [Cleaner](03-cleaner.md) | Transcript cleaning and speaker separation; shared agent runtime (retry, deadline, circuit breaker) |
| 4 | [Extractor](04-extractor.md) | Lead facts from the call, Hinglish numerals and negation |
| 5 | [Scorer](05-scorer.md) | Intent and lead score from call signals plus engagement analytics |
| 6 | [Objections](06-objections.md) | Objection detection with supporting quotes |
| 7 | [Memory](07-memory.md) | Working memory, per-lead profile, episodic recall, forget |
| 8 | [Golden set and evals](08-evals.md) | 20-call golden set, held-out lock, eval harness and ablations |

## Notes
- These are **copies**. The originals stay in [`docs/architecture/`](../architecture/) and are unchanged; the copies here are made from the repo's current versions. If you edit a doc, edit the original and refresh the copy so they do not drift.
- `ports.md` here is the repo version, which includes the later memory-step update (create-only-if-absent, delete methods, `AnalyticsSource`).
- Person B's components are not documented here yet.
