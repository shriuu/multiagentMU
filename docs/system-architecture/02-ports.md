# Ports (adapter layer) architecture

## 1. Architecture diagram
```mermaid
flowchart TB
  subgraph Core[Agents and memory: pure logic]
    A[agents] & M[memory service]
  end
  A & M --> P{{app.ports Protocols}}
  P --> LLM[LLMClient] & STT[SpeechToText] & EMB[Embedder] & VS[VectorStore] & LS[LeadStore] & RC[ResultCache] & Q[JobQueue] & CK[Clock]
  subgraph Tests[Now]
    F[fakes + FaultPlan + FakeClock]
  end
  subgraph Later[After agents work]
    R[Anthropic, Whisper/Deepgram, pgvector, Postgres/CRM, Redis, SQS]
  end
  LLM & STT & EMB & VS & LS & RC & Q & CK -. implemented by .-> F
  LLM & STT & EMB & VS & LS & RC & Q & CK -. later implemented by .-> R
```

## 2. How it was built
- **Dependency inversion**: agents know interfaces only, so real tools plug in later (S's plan) without agent changes, and tests need no network.
- **Async plus explicit timeouts** on every call: agents of one call run in parallel and a slow dependency cannot stall the pipeline.
- **Typed failures**: `PortError(retryable)` and `PortTimeout` tell the retry layer whether to retry or fall back.
- **Fault injection in the fakes** (`FaultPlan`, `FakeClock`): failure and backoff behaviour is tested deterministically with no real waiting.
- **LeadStore uses optimistic versions** so stateless workers racing on one lead cannot overwrite each other; **queue publish is idempotent** via dedupe key.
- **LLMRequest puts the stable system prompt first** to allow prompt caching; responses report cached tokens for cost tracking.
- Rejected: wrapping vendor SDKs directly (lock-in, slow tests), a single mega-interface (hard to fake).

## 3. What it does at runtime
Agent calls `llm.complete(req, timeout_s=...)`. Success returns text plus token/cost counts that go into `AgentMeta`. A retryable error triggers backoff via `Clock.sleep`, then retry; exhausted retries fall back or return a `failed` envelope. Memory reads and writes go through VectorStore/LeadStore the same way. In production the same code runs with real adapters; only wiring changes.

## Tests that prove it
`tests/ports/test_fakes.py`: protocol conformance, fault scripts, timeout, stream, vector ranking and filters, version conflicts, TTL, queue dedupe, instant fake sleep.

## Update (memory step)
`LeadStore.put(expected_version=None)` now means create-only-if-absent (two creators cannot both win); `LeadStore.delete` and `VectorStore.delete_where` were added for right-to-erasure; `AnalyticsSource` was added for the scorer.
