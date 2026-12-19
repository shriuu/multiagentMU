# Agent 4: objection and concern detector

Code: `app/agents/objections/` (`lexicon.py` rules and escalations, `verify.py` model verification, merge and history, `agent.py`), contract `app/contracts/objections.py` (adds `found_by`, `recurring`, `needs_human`, `warnings`), prompt `app/prompts/objections_v1.txt`, seed gold `data/gold/objections.json`. Tests: `tests/agents/objections/`.

## 1. Architecture diagram
```mermaid
flowchart TD
  IN[Transcript + optional ExtractorOutput + prior categories from memory] --> M{masked?} -- no --> F[failed: input_rejected]
  M -- yes --> K[key = transcript + prior categories] --> C{cache hit?} -- yes --> R0[return cached]
  C -- no --> RL[rules on PROSPECT turns: 11 categories in Roman Hindi, Devanagari, English + negation guards + repeated-fee-question rule]
  RL --> ES[escalation rules: refund, complaint, distress as separate objections]
  RL --> LLM{LLM?}
  LLM -- yes --> MP[model proposes objections: cached prefix, JSON schema, 4s timeout, retry, 8s deadline] --> VM[verify: quote exists, prospect-only, injection, escalation needs supporting words, severity and confidence capped] --> MG[merge by category: union evidence, found_by rules+model, agreement boost]
  LLM -- no or fails --> MG
  ES --> MG
  MG --> EX[add loan concern from extractor facts] --> HI[apply history: recurring + one severity level up] --> OR[order: escalations first, severity, explicit]
  OR --> OUT[ObjectionOutput + needs_human + warnings] --> WM[(working memory: objections)]
  OUT --> CA[(cache, status ok only)]
  OUT --> B[Person B: needs_human => red lane, no draft]
```

## 2. How it was built
- **Prospect speech only.** A counsellor saying "many students find the fee too expensive" is not an objection unless the prospect agrees. All rules and all model evidence must come from student or parent turns.
- **Explicit vs indirect (design.md).** `explicit` = stated outright ("bahut mehnga hai", "afford nahi kar sakte"). Indirect = hedges and worried questions: "ghar pe puchna padega" (family approval), "sochna padega" (unexplained hesitation, category other), "placement guarantee hai?", and repeated fee questions (two or more distinct prospect turns asking about fees become an indirect fees concern, but one question does not).
- **Hinglish first-class (S's rule).** Lexicon in Roman Hindi, Devanagari and English across fees, scholarship/loan, placements/return, eligibility, time, relocation, credibility, career fit; family, comparison and hesitation patterns are shared with the scorer (single source of truth, no drift). Quotes stay in original script.
- **Negation guards.** Plain price words skip when a negation or a positive price word sits next to them ("mehnga nahi hai", "fees kam hai", "affordable hai"). Patterns that contain the negation by design ("afford nahi kar sakte", "bharosa nahi") are exempt. This is the same trap the extractor guards: one "nahi" flips the meaning.
- **Escalations are rule-decided and separate.** Refund, complaint and distress phrases (including Hindi/Hinglish and self-harm language) are detected by rules even if the model is down, and each becomes its own objection, so a refund request never hides inside an ordinary fee objection. Any escalation sets `needs_human`, validated by the contract, which Person B routes to the red lane with no draft. The model may not invent an escalation: its flag survives only if the quote itself contains the supporting words. A "refund policy" question is still routed to a human but at medium severity. We deliberately accept some false escalations; a missed distress call is far worse than a wasted human look.
- **Model proposes, code disposes.** Same pattern as the extractor: strict schema, every quote re-verified, injection-like quotes dropped, model-only objections capped at medium severity and 0.7 confidence (0.6 if fuzzy), model-supplied `found_by` and `recurring` ignored. The merge adds an agreement boost when both rules and model find a category. An obedient model that returns "no objections" cannot remove rule findings.
- **Context and memory hooks.** Extractor facts add a financing concern when the prospect needs a loan (verified evidence reused). `prior_categories` (supplied from per-lead long-term memory in the memory step) marks matching categories `recurring` and raises their severity one level, and is part of the idempotency key so history changes the result key. Working memory gets the category list and `needs_human`.
- **Reliability and latency:** one small model call, shared retry, deadline, circuit breaker, cache; model failure degrades to the rules result (still includes every escalation); no LLM configured is a valid rules-only deployment.
- Rejected: one catch-all "sentiment" score (not actionable), letting the model set severity freely, escalations only through the model, merging escalations into category objections, trusting counsellor-introduced concerns.
- **Known limits:** lexicon recall on unusual phrasings and spellings (the model path covers some, verified); distress detection is keyword-based and will miss subtle cases, so it is a safety net and not a clinical tool; severity is a heuristic; the 16 seed calls shaped the lexicon so reported numbers are optimistic (one gold label was corrected after review: an installment question is a financing concern).

## 3. What it does at runtime
1. Reject unmasked; key from transcript hash plus sorted prior categories; return cache hit if present.
2. Rules scan prospect turns, one objection per category (strongest, up to 3 quotes from different turns) plus one per escalation type.
3. Optional model call; verify; merge; add extractor-derived loan concern; apply history; order (escalations first, then severity, explicit first).
4. Build output: `no_objections_found` iff list empty, `needs_human` iff any escalation, warnings explain every drop. Return envelope; write working memory; cache if ok.
Rules-only on 1500 turns is asserted under 2 s.

## Eval (`pytest -s tests/agents/objections/test_gold_eval.py`)
16 seed calls: English, Roman Hinglish, Devanagari, indirect, and traps (counsellor raises the concern, negation, prompt injection, nothing to report, refund and complaint, distress). Category precision 1.00, recall 1.00; escalation recall 1.00 with zero false escalations; trap calls produce nothing forbidden. Optimistic until a held-out set exists.

## Tests that prove it (94 new)
`test_lexicon.py` (36 phrases across scripts, negation and positive-price traps, counsellor ignored, explicit vs indirect, repeated fees, 12 escalation phrases, separate escalation objections, refund policy, evidence substring and one-per-turn, one-per-category) · `test_verify.py` (fabricated, counsellor and wrong-turn quotes, injection, fuzzy cap, unsupported escalation, merge, history, extractor loan concern, ordering) · `test_agent.py` (rules-only, model agreement and additions, hallucination, obedient and injected model, escalation with model down, invented escalation, fault injection, breaker, recurring and key change, cache, unmasked, memory, parallel, latency) · `test_gold_eval.py` · contract tests for `needs_human`/`found_by`.

## Open for review
Whether distress should also page someone beyond the red lane, severity defaults, and the category for unexplained hesitation (`other`).
