# 00 · Shared contracts (Person A + Person B)

Code: `app/contracts/` · JSON Schemas: `docs/schemas/` · Tests: `tests/contracts/`

## Why contracts first
Two people build different agents in parallel. The only thing that must not drift is the shape of data between them. Every agent returns the same envelope, every payload is a strict schema, and the committed JSON Schemas are what Person B codes against. A schema-drift test fails CI if a model changes without the schema (and so the API diff) being regenerated and reviewed.

## Transcript format
`Transcript{call_id, turns[Turn{id, speaker, text, unclear, start_ms?, end_ms?}], masked}`.
- Turn ids are contiguous from 0, so evidence is just `(turn_id, quote)`.
- Two encodings: JSON on the wire, line text (`[3] parent: Fees kitni hai? {unclear}`) for hand-labelled golden calls.
- `content_hash` covers speaker, text and unclear flag only (not call_id or timestamps). Re-ingesting the same words gives the same hash, hence the same idempotency key and cache hits.
- Text is original language, never translated. Hindi, Roman Hindi and Devanagari are first-class in tests.

## Envelope: `AgentResult[T]`
`status` is `ok | degraded | failed`, never inferred.
| status | output | error | other |
|---|---|---|---|
| ok | required | forbidden | |
| degraded | required | optional | `meta.fallback_used` must name the fallback (e.g. rules instead of model). Consumers lower trust. |
| failed | forbidden | required (`code`, counsellor-readable `message`, `retryable`) | |

Error codes: timeout, schema_invalid, evidence_invalid, upstream, input_rejected, circuit_open, internal. `meta` records agent/prompt version, model, latency, attempts, token counts including cached input tokens, cost, and `served_from_cache`.

## Idempotency
`idempotency_key = sha256(call_id | transcript_hash | agent | agent_version | prompt_version | model)[:32]`. Retrying a job or a duplicate queue delivery recomputes the same key, so Person B's queue/merger can dedupe and agents can serve a cached result. Changing the prompt or model changes the key, so stale output is never served.

## Evidence rules (`check_evidence`)
Deterministic code, no model. Normalise case, spacing, punctuation, Unicode form only. Exact substring is `exact`; near-match is `fuzzy` (treat as amber at best); everything else is `failed`. A fuzzy match is rejected when negation words differ (nahi, not, नहीं...), because one dropped "nahi" flips the meaning. Optional `require_prospect` checks the speaker is the student or parent. Every claim in every output carries at least one `Evidence`, and `not_mentioned` is a valid answer for an extracted field (no guessing).

## Agent payloads (summary)
- **cleaner**: cleaned transcript, `usable` (+ reason iff unusable), counts, change log.
- **extractor**: five `Extracted[...]` fields (name, course, budget, timeline, background): status found/not_mentioned/ambiguous, value, confidence 0 to 1, evidence.
- **scorer**: model proposes evidence-backed *signals*; code computes `score` 0 to 100; `band` (hot 70+, warm 40 to 69, cold) must match the score.
- **objections**: category (design.md list), explicit vs indirect, severity, evidence, optional escalation (refund/complaint/distress, always human), `no_objections_found` must equal "list is empty".

## System-design decisions
- **Strict, frozen models** (`extra=forbid`): a hallucinated key is a validation error and enters the retry-then-fallback path, never downstream state.
- **Stateless agents**: everything an agent needs is in its input; durable state lives in memory stores (designed in the memory step), so agents scale horizontally and are safe to run in parallel on one call.
- **Counsellor-readable errors**, no stack traces in payloads.
- **Cost of validation is negligible**: latency tests assert a 2000-turn transcript validates in under 250 ms and an evidence check in under 2 ms.

## Tests (72)
Unit tests for every validator rule; Hypothesis property tests (text round-trip, JSON round-trip, hash invariance, normalise idempotence); negation and speaker rules; envelope state machine; registry cross-agent rejection; idempotency-key sensitivity per component; committed-schema drift; every object schema forbids extra keys; latency budgets.

## Open questions for review
1. Is the envelope's `degraded` status OK for Person B's merger, or do they want only ok/failed?
2. Budget currency defaults to INR, basis enum (total/per_year/per_month): right granularity?
3. Scorer signal list is a first guess; edit `SignalKind` before we write the golden set.

## Next
Agent 1: cleaner and speaker separator (rules first, small model only for speaker attribution when labels are missing; per-call working memory introduced here).
