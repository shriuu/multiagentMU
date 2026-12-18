# Agent 1: transcript cleaner and speaker separator

Code: `app/agents/cleaner/` (rules.py pure logic, agent.py orchestration), `app/agents/runtime.py` (retry, deadline, circuit breaker, reused by every agent), `app/memory/working.py`, prompt `app/prompts/cleaner_speaker_v1.txt`. Tests: `tests/agents/`.

## 1. Architecture diagram
```mermaid
flowchart TD
  IN[CleanerInput: raw segments + labels, masked flag] --> M{masked?}
  M -- no --> F1[failed: input_rejected]
  M -- yes --> K[idempotency key] --> C{ResultCache hit?}
  C -- yes --> R0[return cached, served_from_cache]
  C -- no --> B[build_drafts: NFKC, strip zero-width, remove fillers and noise markers]
  B --> E{empty?} -- yes --> F1
  E -- no --> L[label roles: explicit labels, then cue-based attribution]
  L --> U{unknown turns?}
  U -- no --> MG
  U -- yes --> BR{breaker open or no LLM?}
  BR -- yes --> D[rules_only fallback] --> MG
  BR -- no --> LLM[small model via LLMClient: JSON assignments, 3s timeout, retry, 6s deadline]
  LLM -- ok --> V[validate schema, keep only asked ids] --> MG
  LLM -- fails --> D
  MG[merge same-speaker turns, split over-long turns, renumber] --> US[usability check]
  US --> OUT[AgentResult envelope: ok or degraded] --> WM[(working memory: speaker_roles, cleaned hash)]
  OUT --> CA[(cache, only status ok)]
```

## 2. How it was built
- **Rules first, model only for the gap.** Normalisation, filler removal, role labels, cue-based attribution, merging and splitting are deterministic, microsecond-fast and testable. A small fast model (default `claude-haiku-5-5`) is called only for turns still unknown after rules, so most calls make zero model calls: lowest latency and cost, no model variance on the common path.
- **Never alter meaning.** Cleaning may only delete tokens (fillers, noise markers), apply Unicode NFKC, or re-join words. A Hypothesis property test proves output words are an ordered subsequence of input words, so every later evidence quote still exists. Devanagari virama/joiners are preserved (a real bug caught by tests: `\w` strips combining marks).
- **Fail soft.** Model timeout, error, bad JSON or open circuit gives status `degraded` with `fallback_used="rules_only"`, unknown turns stay `unknown` (honest, not guessed). Only input that cannot be analysed at all fails (`input_rejected`).
- **Model output is untrusted.** JSON validated against a strict schema; assignments for ids we did not ask about are ignored; the transcript goes into the prompt as delimited DATA with an instruction not to obey it, and even a fully obedient model can only set speaker labels, never alter text.
- **Reliability layer in shared `runtime.py`:** exponential backoff capped, total deadline, retry only retryable errors, circuit breaker (open after N failures, half-open after cooldown) so a provider outage costs one fast skip, not N timeouts. Clock is injected so tests are instant.
- **Idempotent and stateless:** key = input hash + agent/prompt/model versions; ok results cached 24h; degraded results are not cached so a recovered model can improve them. Safe to run in parallel on one call or across many.
- **Prompt cache friendly:** stable system prompt first, `cache_system=True`.
- **Memory:** writes `speaker_roles` and `cleaned_transcript_hash` to per-call working memory (single-owner keys, JSON-only, snapshot copy). Nothing goes to long-term memory here; promotion is a later explicit step.
- Rejected: LLM-only cleaning (slow, costly, may rewrite evidence), always paraphrasing for readability (breaks quotes), whole-transcript retries (wasteful, deadline-bound instead).
- Known limits: cue lists are English/Roman-Hindi heavy and small; accuracy is measured on a 4-call mini gold set until the 20-call golden set exists. Speaker diarisation errors from STT beyond what cues can fix go to the model or stay unknown.

## 3. What it does at runtime
1. Reject unmasked input. Compute key; return cached result if present.
2. Clean each segment, drop turns that become empty, tag noise as `unclear`.
3. Map labels to speakers ("Counsellor", "Parent 2" explicit; "SPEAKER_01" via cues like "thank you for calling" or "mera beta"); a lone remaining label beside a known counsellor becomes student.
4. If unknown turns remain, one model call (usually 100 to 400 output tokens). Typical rules-only latency is milliseconds (2000 turns under 0.5 s asserted); model path adds one small call, bounded at 6 s total.
5. Merge same-speaker consecutive turns (gap 2 s when timestamps exist), split turns over 4000 chars, renumber ids from 0, build change log pointing at output turn ids.
6. Usability: needs at least 2 turns and 15 words and some identifiable speaker; otherwise `usable=false` with a counsellor-readable reason (still a valid ok result).
7. Return envelope with tokens, cost, attempts, model and prompt version; write working memory; cache if ok.

## Tests that prove it (70 new)
`test_rules.py` unit and property (fillers, noise, Unicode, label roles, cues, merge/split, usability, subsequence safety, idempotence) · `test_agent.py` (happy path no model call, model resolves speakers, ignored ids, retry on timeout/error/bad JSON, degrade on fatal/timeouts/invalid, circuit breaker, prompt injection, unmasked, empty, unusable, cache hit, degraded not cached, working memory, 25 parallel runs, envelope valid for Person B) · `test_runtime.py` (backoff, deadline, breaker, working memory rules) · `test_golden_and_latency.py` (speaker accuracy at least 95% on mini gold set, latency budget).

## Open for review
Person B: does the merger accept `degraded` with `fallback_used`? Scorer/budget fields unchanged for now.
