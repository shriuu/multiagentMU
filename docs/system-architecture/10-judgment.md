# Judgment architecture

Person B's quality side: the counsellor compliance checker, the summary and next-action writer, the validator that merges every agent into lanes, and the regex masking that runs before text reaches an agent. The platform that runs these is in [09-platform.md](09-platform.md).

## 1. Architecture diagram

```mermaid
flowchart TB
  subgraph MASK["checks/masking.py (ingest)"]
    MK["regex: emails, IDs, long numbers,<br/>spoken digits, names after lead phrases"]
  end
  subgraph COMP["agents/compliance"]
    CR["rules.detect<br/>counsellor turns only, 7 kinds"]
    CM["model proposals<br/>optional"]
    CG["_merge<br/>quote must be in a counsellor turn;<br/>never drops a rule finding"]
    CQ["rules.quality and score<br/>5 checks, penalty per violation"]
  end
  subgraph SUMM["agents/summary"]
    ST["template()<br/>course, timeline, concerns, intent"]
    SM["model draft<br/>optional, reword only"]
    SV["_unsupported<br/>rejects new digits or promise wording"]
    SN["next_action()<br/>ordered rules, no model"]
  end
  subgraph VAL["checks/validator.py"]
    VC["re-validate every envelope,<br/>re-check every quote"]
    VL["lanes: green, amber, red<br/>escalation or HIGH forces red"]
    VB["any red: actions_blocked,<br/>next action = counsellor review"]
  end
  MK --> CR
  CR --> CG
  CM -. "only if quote is valid" .-> CG
  CG --> CQ --> VC
  ST --> SV
  SM -. "rejected: template fallback" .-> SV
  SV --> SN --> VC
  VC --> VL --> VB
  VC -. "missing agent: red" .-> VL
```

## 2. How it was built

- **Rules first.** Compliance and summary are deterministic. A model may add a compliance finding but cannot remove or override a rule finding. A model finding is kept only if its quote is found in a counsellor turn and its kind is new. Its confidence is capped at 0.7 and `found_by` is `model`.
- **Model summary rewords only.** A draft is rejected if it contains a digit not in the call, or promise wording (`guarantee`, `assured`, `will get`, `promise`) not in the call. A rejected draft falls back to the template and the status is degraded. Each key point must also pass these checks and have evidence that exists.
- **Next action is code only.** `next_action()` (`app/agents/summary/agent.py`) is an ordered rule list; the first match wins. The output contract says the action is "always chosen by code, never by the model".
- **Validator is code only.** `validate_and_merge` (`app/checks/validator.py`) re-validates every agent envelope, re-checks every quote against the transcript, and assigns lanes. It does not call a model.
- **Compliance judges the counsellor only.** Rules scan counsellor turns only. Prospect words never produce a violation. Validator claims for compliance require the counsellor speaker.
- **Masking is regex, at ingest.** `stream.py` masks partials and finals before they reach the cleaner. Each call has one `Masker`, so the same value always gets the same tag.
- **Trade-offs.** Negation suppresses a match when a negation word sits within 20 characters before it, or inside it. "We can't guarantee placement" is therefore not flagged. A Hindi negation after the claim also suppresses it, within the same clause ("guarantee nahi de sakte"); "100% placement, tension mat lo" is still flagged. Payment and disrespect rules ignore negation.
- **At scale.** Needed and not built: a hand-labelled gold set for compliance and summary, an approved-facts table so the summary can cite programme facts, and a stronger masker.

## 3. What it does at runtime

Compliance (`ComplianceAgent.run`):

- A transcript that is not masked is refused (`INPUT_REJECTED`).
- Rules detect up to 7 kinds, each with up to 3 evidence quotes, at most 20 violations.

| Kind | Severity | Lane effect in validator |
|---|---|---|
| `guarantee_claim` | HIGH | red |
| `unapproved_discount` | HIGH | red |
| `refund_promise` | HIGH | red |
| `disrespectful` | HIGH | red |
| `off_channel_payment` | HIGH | red |
| `pressure_tactic` | MEDIUM | amber |
| `competitor_disparagement` | MEDIUM | amber |

- A model call, only if an `llm` is passed, goes through `ask_json`. On a PortError or open breaker the result is rules-only with status degraded.
- Five quality checks: greeting, needs discovery, questions answered, next step agreed, and counsellor word share at most 75%.
- Score: percentage of checks passed, minus 40 per HIGH, 20 per MEDIUM and 10 per LOW violation, floor 0.
- `compliant` is true exactly when there are no violations; `needs_human` is true exactly when any violation is HIGH.

Summary (`SummaryAgent.run`):

- The template reads course, timeline, objections and intent. It is capped at 800 characters and 8 key points.
- Next action, first match wins:

| Order | Condition | Action | Due (days) |
|---|---|---|---|
| 1 | Escalation in objections | counsellor_review | 0 |
| 2 | Compliance `needs_human` | counsellor_review | 0 |
| 3 | Objections or scoring missing | counsellor_review | 0 |
| 4 | Explicit disinterest | no_contact | none |
| 5 | Family approval | follow_up_family | 3 |
| 6 | Fee, scholarship or loan concern | send_fee_details | 1 |
| 7 | Commitment or asked next steps, no objections | send_application_link | 1 |
| 8 | Requested callback | schedule_callback | 1 |
| 9 | "Other" objection | clarify_hesitation | 2 |
| 10 | Any other objection | answer_question | 2 |
| 11 | None of the above | send_programme_info | 3 |

Validator (`validate_and_merge`):

- Required agents: extractor, scorer, objections, compliance, summary. Missing or invalid is red.
- Degraded agents are amber.
- Per claim: a quote not found in the transcript is removed and recorded as a red reason; no usable evidence left means red; a speaker mismatch is treated the same way.
- Amber reasons: fuzzy quote, unknown speaker, unclear audio within one turn, confidence below 0.5.
- Contradictions are amber: both committed and disinterested, hot band with escalation, shared budget or timeline the extractor missed, and counsellor quoting more than one fee amount.
- Lane is the worst of all claims. Red sets `actions_blocked` and changes the next action to counsellor_review, unless it is already no_contact or counsellor_review.

Masking (`Masker.mask`), in order: emails, spoken emails, PAN-style IDs, runs of 9 to 18 digits (single spaces or hyphens allowed between them), spoken digit runs of 8 or more words, then names after "my name is", "this is", "mera naam", "my son is", "my daughter is" or "मेरा नाम". Tags look like `<PERSON_1>`.

Latency and cost: in the rules-only golden dev run, compliance and summary averaged 0 to 1 ms at zero cost (one local run). With a model, each attempt is capped at 4 s, with 2 attempts and an 8 s deadline per call (`app/agents/common.py`), and structured output is capped at 900 tokens.

Stored where: the `MergedReport` JSON, with evidence quotes, is in the dashboard `reports` table.

Limits (as built):

- Masking is regex only. Names are caught only after a lead phrase. "This is" followed by any capitalised word is also tagged, so a place name can be tagged as a person.
- No hand-labelled gold set for compliance or summary. The golden set labels extractor, scorer and objections only.
- No approved-facts table and no follow-up message drafter, so the summary cannot cite programme facts.
- Rules cover English, Roman Hindi and Devanagari patterns only.
- No real LLM is wired, so the model paths are not exercised by the CLI.

## Tests that prove it

Tests are in `tests/judgment`. Run `python -m pytest tests/judgment`. The streaming STT tests in that folder cover `transcription/stream.py` and are listed in [09-platform.md](09-platform.md).

| Claim | Test file | Examples |
|---|---|---|
| Each violation kind is detected in a counsellor turn; every kind has a case | `tests/judgment/test_compliance.py` | `test_each_violation_kind_is_detected_in_counsellor_turn`, `test_every_violation_kind_has_a_case` |
| Negated claims (before, or Hindi negation after) are not flagged; prospect turns never flagged | `tests/judgment/test_compliance.py` | `test_negated_guarantee_is_not_flagged`, `test_negation_after_the_claim_is_not_flagged`, `test_prospect_turns_are_never_flagged` |
| Model finding kept only with a counsellor quote, capped at 0.7; model outage or timeouts degrade to rules | `tests/judgment/test_compliance.py` | `test_model_finding_with_quote_not_in_counsellor_turn_is_dropped`, `test_model_timeouts_after_retries_degrade_to_rules_only` |
| Next-action order; missing inputs never unlock a forward action; family follow-up due in 3 days | `tests/judgment/test_summary.py` | `test_next_action_priority_order`, `test_missing_objections_or_scoring_never_unlocks_a_forward_action` |
| Model summary with a new number or promise is rejected; unsupported key point dropped; model down uses template | `tests/judgment/test_summary.py` | `test_model_summary_with_number_not_in_call_is_rejected`, `test_model_down_degrades_to_template` |
| Validator lanes: clean call green, invented quote red and listed as dropped, missing agent red and blocks actions, escalation red, unclear turn and low confidence amber, two fee amounts a contradiction | `tests/judgment/test_validator.py` | `test_missing_agent_result_is_red_and_blocks_actions`, `test_unclear_turn_is_amber_not_red` |
| Masking: email, phone, spoken digits, Hindi and Roman names, stable tags within a call | `tests/judgment/test_masking.py` | `test_same_value_gets_same_tag_within_a_call`, `test_spoken_hindi_digits_are_masked` |
| Committed compliance, summary and merged-report schemas match the models | `tests/contracts/test_schema_drift.py` | — |

Not covered by any test: the five compliance quality checks and the score formula (`rules.quality`, `rules.score`); the `compliant` and `needs_human` validator in `app/contracts/compliance.py`. Tests assert their values on agent output, but no test checks that an inconsistent `ComplianceOutput` is rejected. Also not covered: the masking of "this is" followed by a capitalised word. These are checked only by the manual golden run in [09-platform.md](09-platform.md).
