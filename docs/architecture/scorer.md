# Agent 3: intent and lead-quality scorer (call evidence + engagement analytics)

Code: `app/agents/scorer/` (`signals.py` call signals, `engagement.py` analytics scoring, `combine.py` blend and hard rules, `agent.py`), contract `app/contracts/analytics.py` + `scoring.py`, port `AnalyticsSource` (+ `FakeAnalytics`), prompt `app/prompts/scorer_v1.txt`, seed gold `data/gold/scorer.json`. Tests: `tests/agents/scorer/`.

## 1. Architecture diagram
```mermaid
flowchart TD
  IN[Transcript + lead_id + as_of + optional ExtractorOutput] --> M{masked?} -- no --> F[failed: input_rejected]
  M -- yes --> AN[AnalyticsSource.events lead window 30d: 2s timeout, retry, own breaker]
  AN -- fail --> CO[fallback call_only]
  AN -- ok --> FL[drop other leads' events] --> DG[events digest]
  DG --> K[idempotency key = transcript + lead + digest + day] --> C{cache hit?} -- yes --> R0[return cached]
  C -- no --> RS[rule signals on prospect turns, Hinglish lexicon] --> MD{LLM?}
  MD -- yes --> LM[model proposes signals: cached prefix, JSON schema] --> VS[verify quotes, prospect-only, injection, force polarity, cap conf] --> MG[merge with rules]
  MD -- no/fail --> MG
  MG --> CS[call_score from weighted signals]
  FL --> ES[engagement score: bot/scanner filter, dedupe, caps, decay, scale] 
  CS & ES --> CB[combine: ramped blend + hard rules + alignment] --> OUT[ScoringOutput: score, band, call_score, engagement_score, alignment, signals, reasons, next action]
  OUT --> WM[(working memory: intent)]
  OUT --> CA[(cache, status ok only)]
```

## 2. How it was built
- **Numbers come from code, never from the model.** The model may only propose signals with quotes; rules also detect them. Each signal kind has a fixed polarity and weight, counted once. This keeps scores reproducible, explainable ("why 74?" is a list of signals and engagement contributions) and immune to a model saying "score 100".
- **Evidence for every call signal:** quote must exist in a student/parent turn (counsellor speech is never intent), negation guards stop "join nahi karunga" reading as commitment, injection-like quotes are dropped, model-only signals are capped at confidence 0.7 and model polarity is overridden by the canonical one.
- **Hinglish lexicon (S's rule):** Roman Hindi, Devanagari and English for fees, deadline, next steps, family approval ("ghar pe puchna padega", "papa se baat", "घर पर पूछना पड़ेगा"), non-committal ("sochna padega", "baad mein bataunga"), commitment ("admission lena hai", "register kar do"), disinterest ("interested nahi", "रुचि नहीं", "call mat karo"), callback ("kal call karo"). The model prompt carries the same examples.
- **Engagement analytics (S's ask) behind a port.** `AnalyticsSource.events(lead_id, since, until, ...)` returns normalised `AnalyticsEvent`s: email open/click, web visit, page view (pricing/apply/admissions/...), brochure download, session registered/attended (typically via an email invite), form submit, application started/submitted, unsubscribe/bounce/spam. Candidate real sources: HubSpot, Mailchimp, Brevo, GA4, PostHog, Segment, Zoom/ON24 (not wired; the fake supports fault injection).
- **Engagement scoring is robust to analytics noise:** opens are near-worthless and capped (Apple Mail privacy prefetch); clicks within 3 s of send are link scanners and ignored; source-flagged bots ignored; per-bucket caps stop one noisy channel from maxing the score; positive events decay with a 14-day half-life, negative ones (unsubscribe, bounce, spam) do not decay or stack; duplicates, future and out-of-window events ignored; result is independent of event order. Raw points are kept in `contributions` for explainability; the 0-100 score scales so 60 raw points = 100 (about a submitted application).
- **Matching call with analytics (`combine.py`):** engagement weight ramps from 0 to 40% as tracked events go 0 to 5 (sparse data says little). No lead id, source down, or no events in the window means call-only scoring, so a brand-new lead is never punished for having no tracked activity. Hard rules beat the blend: explicit disinterest caps at 25; unsubscribe plus a guarded call caps at 25; stated commitment floors at 60 (unless disinterest); a submitted application floors at 70. `alignment` reports `aligned`, `call_stronger` (keen on the call, quiet online: confirm contact details, send link), `engagement_stronger` (guarded on the call, active online: follow up within 24h), `no_activity`, `no_analytics`. That disagreement is the actionable part for a counsellor.
- **Safe identity:** events whose `lead_id` differs from the requested lead are discarded with a reason, even if an adapter leaks them; the contact-to-lead identity mapping itself is the orchestrator/CRM's job (`lead_id` is an input).
- **Reliability and latency:** analytics and LLM each have separate timeouts, retry, deadline and circuit breaker. Analytics failure gives `degraded` (`call_only`), model failure gives `degraded` (`rules_only`), both still return a real score; neither is cached. The idempotency key includes the events digest and the day, so new activity re-scores while retries are free. Rules-only scoring of 500 events is under 0.5 s in tests.
- **Next best action is a fixed template** by state (disinterest: do not chase; commitment: send application link; family approval: offer a family-reviewable call/brochure; ...). It never invents facts, discounts or promises.
- **Memory:** reads extractor facts (budget, timeline) as signals; writes `intent` to per-call working memory. A per-lead score history (trend, "was hot last week") belongs to the long-term memory step through `LeadStore`; deliberately not here.
- **Found along the way:** `normalise()` stripped Devanagari vowel signs (`\w` excludes combining marks), turning "नहीं" into "नह" and silently disabling Hindi negation checks in evidence matching. Fixed by stripping punctuation by Unicode category, with regression tests.
- Rejected: model-produced scores or percentages; equal 50/50 blend regardless of data volume; counting raw opens; trusting adapters to filter by lead; penalising leads with no tracked history.
- **Known limits:** weights, caps, half-life and thresholds are first-principles, not fitted; calibrate against real conversion data once it exists. The 11 seed leads informed the rules (two gold labels were corrected after review as genuine conflicts, and the ramped blend was added after a sparse-analytics case scored too low), so reported accuracy is optimistic.

## 3. What it does at runtime
1. Reject unmasked or naive `as_of`. Fetch the lead's events for 30 days (2 s timeout, 2 attempts); on failure continue call-only.
2. Build the key from transcript hash, lead, events digest and day; return a cache hit if present.
3. Detect signals by rules on prospect turns; optionally one model call (about 4 s timeout) whose proposals are verified and merged.
4. Compute call score (50 plus weighted signals), engagement score, then combine with hard rules and alignment; pick the next action and reasons.
5. Return the envelope (tokens, cost, attempts, fallback), write working memory, cache if ok.

## Eval (`pytest -s tests/agents/scorer/test_gold_eval.py`)
11 seed leads: English, Roman Hinglish, Devanagari, parent, conflicting call vs behaviour, bot clicks, negation, counsellor-only speech, unsubscribe, submitted application. Band accuracy 11/11, alignment 11/11, signal precision 0.95, recall 1.00; forbidden-signal and quote-existence checks pass.

## Tests that prove it (about 95 new)
`test_engagement.py` (value cases and Hypothesis properties: bounded, order-independent, adding a positive event never lowers the score, redelivery idempotent) · `test_signals.py` (35 Hinglish/English/Devanagari phrases, negation and look-alikes, counsellor ignored, quote-is-substring, model verification and merge) · `test_combine.py` (blend ramp, alignment boundaries, hard rules, action text) · `test_agent.py` (end to end, analytics fault injection and breaker, other leads' events, cache invalidated by new activity, model hallucination and injection, determinism, parallel runs, latency) · `test_gold_eval.py` · contract tests for the new schemas.

## Open for review
Weights and thresholds (hot 70 / warm 40, engagement scale, caps), whether `requested_callback` should be positive, and which real analytics source to wire first.
