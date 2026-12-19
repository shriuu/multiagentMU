# Golden set and eval harness architecture

Standing rule (S): every feature ships (1) an architecture diagram, (2) how it was built, (3) what it does at runtime.

## 1. Architecture

```mermaid
flowchart LR
  subgraph Data["data/golden (20 calls)"]
    DEV["dev.json<br/>15 calls: may tune on these"]
    HELD["heldout.json<br/>5 calls: report only"]
    LOCK["HELDOUT.sha256<br/>committed lock"]
  end
  GOLD["app/evals/golden.py<br/>load + build events + lock check"]
  subgraph H["app/evals/harness.py"]
    CFG["config:<br/>rules | no_analytics |<br/>hallucinating | model_down | live"]
    RUN["per call:<br/>extractor, then scorer, then objections<br/>(real agents, fake ports)"]
    SC["score_call:<br/>field P/R, band and alignment acc,<br/>signal P/R, category P/R,<br/>escalations, forbidden hits"]
    ST["AgentStats:<br/>p50/p95 latency, tokens, cost,<br/>degraded/failed counts"]
  end
  CLI["python -m app.evals<br/>--split --config --json --misses"]
  DEV --> GOLD
  HELD --> GOLD
  LOCK --> CLI
  GOLD --> RUN
  CFG --> RUN
  RUN --> SC
  RUN --> ST
  SC --> CLI
  ST --> CLI
  CLI -->|"table + JSON + misses"| OUT["PR / CI / S"]
  LIVE["LLMClient factory<br/>(Anthropic adapter, wired later)"] -.->|"llm_factory"| CFG
```

## 2. How it was built (decisions and trade-offs)

**One unified golden set instead of three seed files.** Each call carries one transcript, its analytics events, and gold for all three agents, so a single run exercises the whole A-side slice the way production will. The earlier seed files stay as unit-level regression data.

**Designed mix, not convenience.** 20 calls: 4 clear English, 6 Hinglish (Roman, Devanagari, parent speaker, spoken numerals), 4 indirect (family approval, comparison, placements and time worries), 6 traps (counsellor-quoted fee, prompt injection, salary-not-budget, negated amount plus bot clicks, refund and complaint, distress). Every trap names what must *not* appear (`forbidden`), so the set rewards abstaining over guessing.

**Held-out discipline is enforced by code, not trust.** The 5 held-out calls were written without opening the rule code and are covered by a committed sha256 lock. `python -m app.evals` refuses to print held-out numbers if the lock is broken, and `test_heldout_is_locked` fails CI on any edit. Held-out misses are *reported, not fixed*: fixing them would turn them into a second dev set. The held-out split covers every call kind (one clear English, two Hinglish incl. Devanagari, one indirect, one escalation trap).

**Configs make ablations a flag, not a project.**
- `rules`: no model; the deterministic CI baseline.
- `no_analytics`: scorer without the analytics port, to see what engagement data adds.
- `hallucinating`: a hostile fake model returns confident nonsense (fake name, course, a 5 crore budget, commitment signals, fabricated objections) attached to *real* prospect quotes, so only semantic checks can stop it.
- `model_down`: every model call times out; measures degraded-mode quality.
- `live`: any `LLMClient` factory. The Anthropic adapter is not built yet (real tools come after the agents), so no live-model numbers exist yet. The knob `allow_unsupported_model_findings` is the thing live runs should A/B.

**Metrics follow the agents' incentives.** Extractor: field-level precision/recall where abstaining costs recall but never precision; short phrase fields (timeline, course, education) match by containment, because gold labels a phrase, not the model's exact span. Scorer: band accuracy, alignment accuracy (only where gold says), signal P/R. Objections: category P/R, escalation precision/recall, `needs_human` consistency. Everything also sliced by call kind.

**Trade-off: real quotes are not enough.** The first `hallucinating` run (before the fix) dropped signal precision from 0.84 to 0.35 and objection precision from 0.71 to 0.18: a model could attach a *true* quote to a *false* claim and the verifier only checked the quote existed. Fix: model-proposed signals and objections must now also lexically support the claimed kind or category. The cost is that the model cannot add findings beyond the lexicon until live evals show the paraphrase recall is worth the risk (the `allow_unsupported_model_findings` knob, which also changes the idempotency key so cached results never mix policies).

**Second bug the harness found.** A hostile model attaching a negated quote to a bogus budget became `ambiguous` and *suppressed* the correct rule-found budget. Fix: when the model's field is not `found` and rules have verified evidence, rules fill it (confidence capped). Regression test added.

## 3. What it does at runtime

1. `load(split)` builds `Transcript` objects and `AnalyticsEvent`s (fixed `as_of`, deterministic ids) from the JSON.
2. For each call and config, the real extractor, scorer (with `FakeAnalytics`) and objection agent run on fake ports and a manual clock. The scorer and objections receive the extractor's facts, as in the pipeline.
3. `score_call` accumulates field, signal, category, escalation, band and alignment tallies overall and per call kind, and records every miss as a readable line (`call.field: predicted X, gold Y`).
4. Latency is real wall time per agent call; tokens and cost come from each result's `meta` (zero on the rules path).
5. The CLI prints a markdown table, optionally the misses and a JSON dump. Held-out requests verify the lock first.

```
python -m app.evals --split dev --misses
python -m app.evals --split heldout --json results.json
```

CI gates (tests/evals): dev floors on the rules path; held-out *safety* floors (escalation recall 1.0, zero forbidden hits, extractor precision at least 0.8); hostile-model and model-down runs must equal the rules baseline exactly; the analytics ablation must lose alignment accuracy; latency p95 under 150 ms per call.

## Results (rules path, no live model)

| split | calls | extractor P/R | band acc | alignment acc | signal P/R | objection P/R | escalation P/R |
|---|---|---|---|---|---|---|---|
| dev | 15 | 0.95 / 1.00 | 0.53 | 0.33 (3 labelled) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| held-out | 5 | 0.90 / 0.90 | 0.40 | 1.00 (1 labelled) | 1.00 / 0.80 | 0.83 / 0.83 | recall 1.00 |

Dev numbers are optimistic by construction (I fixed rules against them). Held-out is the honest number, and it is tiny (5 calls), so treat each point as noise-prone. Held-out before the dev fixes: extractor 0.89 / 0.80, signals 1.00 / 0.70.

Ablations (same on dev and held-out): `hallucinating` and `model_down` equal `rules` exactly. `no_analytics` loses all alignment accuracy (0.33 to 0.0 dev, 1.0 to 0.0 held-out) but band accuracy does not improve with analytics on this set (dev 0.53 with, 0.60 without).

Known gaps, reported not fixed (held-out, from `--misses`):
- `B.E. in Mechanical`: the rules keep only the degree token, gold is the full phrase.
- "Apply kaise karna hai?" is missed as a next-steps signal (the lexicon has "kaise apply", not "apply kaise").
- "Thoda adjust kar lenge" after a counsellor-stated 14 lakh fee: gold expects a fees objection, rules see none. This label is arguable, since the student never complained.
- "मैं घर पर पूछकर बताऊँगा" is found as family approval but gold also wants non-committal.
- A refund and complaint call also raises a `fees` objection (the refund escalation maps to the fees category), counted as an extra category.
- Band calibration, below.

**The weak spot is band calibration, not extraction.** Band accuracy is 0.53 dev and 0.40 held-out. Clear hot calls with four positive signals land at 55 to 69, below the 70 cut; calls where the prospect said almost nothing sit at the neutral 50 (warm) when a person would call them cold. These weights and thresholds were set from first principles and need real conversion data or S's definition of "hot" before tuning; tuning them on 15 calls would just overfit.

## Not covered yet
- Live-model numbers (needs the Anthropic adapter), cost per call, prompt-cache hit rates.
- More than 20 calls: 5 held-out calls give very wide error bars.
- Cleaner eval (its own mini gold set exists; not part of this harness).
