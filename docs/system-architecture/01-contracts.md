# Shared contracts architecture

## 1. Architecture diagram
```mermaid
flowchart LR
  subgraph PersonA[Person A agents]
    C[cleaner] --> E[extractor]
    C --> S[scorer]
    C --> O[objections]
  end
  T[(Transcript JSON / line text)] --> C
  E & S & O & C --> ENV[AgentResult envelope<br/>status, output, error, meta, idempotency_key]
  ENV --> V[Person B validator/merger<br/>validate_result by agent name]
  REG[registry.py] -. schemas .-> V
  REG --> JS[docs/schemas/*.json committed]
  JS -. drift test .-> REG
  EV[check_evidence: deterministic code] -. verifies quotes in .-> ENV
```

## 2. How it was built
- **Contract first**: two people build in parallel, so the only shared thing is data shape. Pydantic models are the source; JSON Schemas are generated and committed so Person B can code in any tool, and a drift test turns any model change into a visible, reviewed diff.
- **Strict and frozen** (`extra=forbid`, immutable): a hallucinated key becomes a validation error that enters retry-then-fallback instead of silently flowing downstream. Trade-off: prompts must be exact; that is what retries are for.
- **One envelope for all agents** with explicit `ok | degraded | failed`, so the orchestrator never infers success. `degraded` exists because a rules fallback is better than no answer, but must name itself.
- **Evidence is code, not a model**: normalise only case/space/punctuation/Unicode; exact vs fuzzy; reject fuzzy where negation words differ (one dropped "nahi" flips meaning). Trade-off: a few valid paraphrases are rejected, which is the safe direction.
- **Idempotency key** = hash of call, transcript content, agent, agent version, prompt version, model. Content hash ignores call_id and timestamps so re-ingests hit caches; a prompt or model change invalidates automatically.
- **Score computed by code from model signals** so numbers are reproducible and explainable.
- Rejected: free-form dicts (drift), model-reported confidence as a gate (not checkable), sequential-only data shapes (we want parallel agents).

## 3. What it does at runtime
1. Intake builds a `Transcript` (contiguous turn ids, masked flag) and computes `content_hash`.
2. Orchestrator computes the idempotency key per agent; a cache hit returns the stored envelope with `served_from_cache`.
3. Agent runs, returns `AgentResult`; invalid model output is a `schema_invalid` failure after bounded retries, quotes that do not exist are `evidence_invalid`.
4. Validator calls `validate_result(agent, payload)`, which also rejects an envelope claiming a different agent.
5. Cost: validating a 2000-turn transcript takes well under 250 ms; an evidence check under 2 ms (latency tests).

## Tests that prove it
`tests/contracts/`: test_transcript (round-trip, hash, id rules), test_evidence (negation, speaker, Devanagari), test_outputs (field rules), test_envelope (state machine, idempotency), test_schema_drift, test_latency.
