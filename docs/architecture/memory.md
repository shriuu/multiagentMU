# Memory system: working, long-term (per lead) and episodic (semantic retrieval)

Code: `app/memory/` (`working.py` per call, `models.py`, `rules.py` pure write rules, `text.py` Hinglish canonical form, `service.py`), plus the A-side composite `app/agents/pipeline.py`. Ports: `LeadStore`, `VectorStore`, `Embedder`. Tests: `tests/memory/`, `tests/agents/test_pipeline.py`.

## 1. Architecture diagram
```mermaid
flowchart LR
  subgraph Call[One call]
    WM[(Working memory<br/>speaker roles, lead facts, intent, objections<br/>single-owner keys)]
    CL[cleaner] --> EX[extractor] --> SC[scorer]
    EX --> OB[objections]
    CL & EX & SC & OB <--> WM
  end
  subgraph LT[Long-term, per lead]
    LS[(LeadStore: LeadProfile<br/>facts + provenance, objection and intent history,<br/>processed call ids, pending episodes, expiry)]
  end
  subgraph EP[Episodic index, derived]
    VS[(VectorStore: one vector per past call<br/>prospect words + category tags, canonical Hinglish)]
  end
  MS{{MemoryService}}
  MS -- load_context: facts, prior categories, trend --> OB
  MS -- READ at start, concurrent with cleaning --> LS
  OB & SC & EX -- verified results only --> MS
  MS -- WRITE at end: CAS + pure merge rules --> LS
  MS -- embed + upsert idempotent --> VS
  MS -- recall: same lead (summaries) or global (anonymised) --> VS
  MS -- forget: delete profile + delete_where lead --> LS & VS
```

## 2. How it was built
**Three layers, different jobs.**
- *Working memory* (per call, in process): a shared scratchpad with single-owner keys and JSON-only values; dies with the call. Nothing durable and nothing unverified lives here beyond the call.
- *Long-term per-lead profile* (source of truth, `LeadStore`): verified facts with provenance (call, quote, event time), objection history, intent history and trend, processed call ids, retention date. Small, structured and auditable, so a counsellor can see why the system believes something.
- *Episodic memory* (derived, `VectorStore`): one embedding per past call so "have we heard this before?" works semantically. It is rebuildable from the profile's pending queue and transcripts, so losing it never loses truth.

**Write rules (W1 to W5, pure functions in `rules.py`, property-tested).**
1. Only verified, evidence-backed `found` facts at confidence 0.5 or more are written; failed agent results are never memorised; absence or ambiguity never erases a fact.
2. Event-time ordering: a late-arriving older call cannot overwrite a newer fact (it goes into the bounded history). The final fact is independent of processing order (property test).
3. The name is sticky: replaced only by a clearly more confident observation (margin 0.2).
4. A call id is recorded once: duplicate deliveries and re-runs are no-ops, so retries and at-least-once queues are safe.
5. All lists are bounded (history 5, intents 20, objections 30, calls 100, pending 20).
6. Only masked text ever enters memory; unmasked input is refused. Profiles expire (default 365 days) and an expired profile reads as unknown.

**Read rules.** At call start, load profile concurrently with cleaning. Agents get derived context, not raw priors: the objection detector gets `prior_categories` (categories raised on OTHER calls, so a re-run of the same call is stable) and marks repeats `recurring`. Prior facts are deliberately NOT injected into the extractor prompt (priming risk: the extractor must report what was said on this call; consistency with the profile is checked afterwards by comparing, not by suggesting). Counsellors get facts, trend and similar past calls.

**Reliability.** Memory is best effort: store down gives an empty degraded context and calls proceed; writes report `stored=False` instead of raising; breakers and retries are shared with agents. Profile writes use optimistic concurrency (create-if-absent, version check, re-read, re-apply the pure merge, up to 8 attempts with backoff), so concurrent writers on one lead lose nothing (tested with an interleaving store). If the embedder or vector store is down, the profile is still written and the episode is queued in `pending_episodes`; `reindex_pending` drains it (idempotent upserts).

**Semantic retrieval and Hinglish.** The embedded text is the prospect's own words (the counsellor's pitch is noise) plus category tags, normalised through a Hinglish canonical form (nahi/nahin/nhi/नहीं become one token; फीस/fee/fees, महंगा/mehnga, लोन/loan and so on). With a real multilingual embedder this is a bonus; with the fake it makes cross-script retrieval testable (a Devanagari query finds a Roman-script episode). Ranking = cosine similarity times a recency factor (half-life 90 days), minimum similarity 0.2, top-k.

**Privacy and isolation.**
- Same-lead recall filters inside the vector store (not after), and a property test over random multi-lead data proves lead A never sees lead B.
- Cross-lead ("how did similar calls go") recall excludes the asking lead, hashes call ids, and returns only categories, band and escalation flag: no text, no lead id.
- `forget(lead_id)` deletes the profile and every episode (`delete_where`), idempotently. Retention expiry hides then replaces stale profiles.
- Poisoning: only verifier-approved facts are written, so prompt-injected claims never reach memory.

**A-side pipeline (`PersonAPipeline`).** clean, then extract, then scorer and objections in parallel (asserted faster than sequential), then memory write. An unusable or failed clean stops with a counsellor-readable reason; one agent crashing or failing never discards the others; memory failure only marks the analysis `degraded`. Person B's orchestrator can mirror these rules.

Rejected: storing raw transcripts in long-term memory (PII and size), letting any agent write facts directly, a single global lead-agnostic vector index with post-filtering, last-write-wins by arrival time, injecting prior facts into extractor prompts, LLM-summarised memory (hallucination risk; summaries are deterministic excerpts).

**Known limits.** Real embedding quality and thresholds (min similarity, recency half-life) need tuning with real calls; lead identity resolution (which contact is which lead) is the CRM/orchestrator's job; no cross-lead deduplication of people; the vector payload `summary` holds masked prospect words, so the vector store must be access-controlled like the lead store; trend uses only the last two calls.

## 3. What it does at runtime
1. Call arrives with `lead_id`. `load_context` starts in parallel with cleaning (profile read, retries, breaker).
2. Agents run; objection detector receives prior categories; everything verified goes into the call's working memory.
3. After scoring: embed episode text, upsert vector (id `lead:call`), then CAS-write the profile (facts, objection events, intent point, call id). If vector writing failed, the episode is queued on the profile.
4. Later calls recall similar past episodes (same lead with summaries) and see trend and recurring objections. `reindex_pending` repairs gaps; `forget` erases.

## Tests that prove it (55 new)
`test_rules.py` (provenance, confidence floor, absence, event-time ordering and its permutation property, same value refresh, sticky name, history bound, idempotence, trend, prior-category exclusion, escalation memory, bounds) · `test_service.py` (empty context, remember and load, duplicate delivery, degraded vs failed results, unmasked refusal, concurrent writers, transient and permanent store faults, breaker, embedder outage with pending and reindex, ranking by similarity and recency, anonymised global recall, lead isolation property, forget, retention, degraded similar search) · `test_text.py` (script and spelling canon, idempotence, prospect-only episode text, bounds, Devanagari-to-Roman retrieval) · `test_pipeline.py` (full Hinglish flow, second call sees memory, idempotent re-analysis, parallelism, unusable and unmasked stops, total model outage with escalation, crashing agent, memory outage, 20 concurrent leads, latency budget) · port tests for `delete`, `delete_where`, create-only-if-absent.

## Open for review
Retention period (365 days), whether cross-lead recall should exist at all in production, and who owns lead identity resolution.
