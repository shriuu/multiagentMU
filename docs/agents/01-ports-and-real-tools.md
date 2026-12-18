# 01 · Ports (adapter interfaces) and plan for real tools

Code: `app/ports/` · Tests: `tests/ports/`

## Rule
Agents import only `app.ports` Protocols, never a vendor SDK. A real tool is an adapter written after the agents work; swapping it in changes no agent code. Every port is async (agents run in parallel on one call), takes an explicit timeout, and raises `PortError(retryable=...)` / `PortTimeout`, which drives retry-then-fallback.

| Port | Used by | Candidate real tools (not wired) | Fake behaviour |
|---|---|---|---|
| LLMClient (complete, stream) | cleaner (speaker attribution), extractor, scorer, objections | Anthropic API: small fast model for extraction, prompt caching via stable `system` prefix, structured output via `json_schema` | scripted replies, token counts, delay, fault script |
| SpeechToText | intake (Person B) | Whisper, Deepgram, AssemblyAI with diarisation | fixed segments |
| Embedder | memory: semantic retrieval | Voyage, OpenAI embeddings, local sentence-transformers | deterministic hashed bag-of-words |
| VectorStore (namespaced, filterable) | memory: past-call retrieval | pgvector (Postgres already in stack), Qdrant | in-memory cosine |
| LeadStore (optimistic versions) | per-lead long-term memory | Postgres; later a CRM (HubSpot, Salesforce, Zoho) | in-memory with version conflicts |
| ResultCache | idempotent re-serve by `idempotency_key` | Redis or Postgres table | TTL via fake clock |
| JobQueue (dedupe key) | Person B orchestrator | Postgres SKIP LOCKED, Redis streams, SQS | in-memory, dedupes |
| Clock | retries, backoff, timeouts | system clock | manual time, instant sleep |

## Why these shapes
- **Fault injection built in**: `FaultPlan("timeout","error","ok")` scripts failures so retry, fallback and circuit-breaker tests are deterministic and take no wall time (`FakeClock`).
- **Optimistic concurrency** on LeadStore: stateless agents can race on one lead; losers retry on conflict instead of overwriting.
- **Idempotent publish**: duplicate queue deliveries return False.
- **Cache-friendly requests**: `LLMRequest` puts the stable system prompt first with `cache_system=True`; responses report cached input tokens for the envelope's `meta`.
- Contract tests assert each fake satisfies its Protocol; later a shared conformance suite will run the same tests against real adapters.

## Integration order after all agents are built
1. LLM adapter (Anthropic) plus eval run on the golden set. 2. pgvector + embedder for memory. 3. Postgres LeadStore, cache. 4. STT. 5. CRM sync, queue (with Person B).
