# Platform architecture

Person B's harness: the orchestrator that runs one call end to end, a SQLite job queue with leases and retries, the model wrapper with fallback, streaming transcription with batch fallback, and the outputs (dashboard and CRM payload). The judgment side (compliance, summary, validator, masking) is in [10-judgment.md](10-judgment.md).

## 1. Architecture diagram

```mermaid
flowchart LR
  subgraph IN["Input"]
    CLI["app/run.py<br/>files or --golden"]
    STT["transcription/stream.py<br/>live STT, batch fallback"]
  end
  subgraph Q["Queue and worker (SQLite)"]
    SUB["submit()<br/>dedupe: call_id + input hash"]
    JQ["SqliteQueue<br/>120 s lease, 3 attempts"]
    W["Worker<br/>4 claim loops, 90 s job timeout"]
  end
  subgraph O["Orchestrator (graph/state.py)"]
    AN["analyse, 30 s<br/>clean, then extract,<br/>score and objections in parallel"]
    CO["compliance, 12 s<br/>starts when transcript is ready"]
    SU["summary, 12 s"]
    V["validate_and_merge<br/>lanes: green, amber, red"]
    D["deliver, 10 s per sink"]
  end
  LLM["llm.py FallbackLLM<br/>routes, breaker, cost<br/>(not wired by run.py)"]
  DB["DashboardStore<br/>SQLite, --db"]
  HTML["dashboard.html<br/>--html"]
  CRM["CrmWebhookSink<br/>https only, not wired"]
  CLI --> SUB --> JQ --> W --> AN
  AN -. "on_transcript" .-> CO
  AN --> SU
  CO --> SU
  SU --> V --> D
  D --> DB --> HTML
  D -. "not wired" .-> CRM
  AN -. "FAILED: retry or dead" .-> JQ
  CO -. "timeout: no result, red" .-> V
  STT -. "process_audio: no entry point" .-> AN
  LLM -. "llm port, optional" .-> AN
  W -. "ack, fail, dead" .-> JQ
```

## 2. How it was built

- **Order fixed in code.** `Orchestrator._process` (`app/graph/orchestrator.py`) runs the A-side pipeline, then compliance, summary, validation and delivery. No model chooses a step.
- **Plain state machine, not LangGraph.** `app/graph/state.py` holds a transition table. `CallState.to` raises `IllegalTransition` for any move not listed, so a bug cannot skip validation. The root README still lists LangGraph in its stack; this build does not use it.
- **Compliance starts early.** The pipeline calls `on_transcript` as soon as the cleaner returns a usable transcript. The orchestrator starts compliance then, in parallel with extraction, scoring and objections. Summary waits for it.
- **Containment by timeout.** Every stage has a timeout (section 3). `_bounded` turns a crash or timeout into a missing result, and the validator marks a missing required agent red. One agent cannot lose the whole call.
- **Queue semantics without Postgres.** `SqliteQueue` (`app/graph/queue.py`) is a SQLite table with leases. Its docstring says a Postgres `SKIP LOCKED` adapter would keep the same semantics. Ack and fail require the lease token, so a stale worker cannot overwrite a newer attempt. Publish is idempotent on `call_id:input_hash`.
- **Model wrapper.** `FallbackLLM` (`app/llm.py`) tries routes in order, skips a route whose `CircuitBreaker` is open, and falls back only before the first streamed chunk. It records cost per call from a `PRICES` table in the same file. The prices are hard-coded and need a manual refresh.
- **Streaming STT with batch fallback.** `transcribe_stream` (`app/transcription/stream.py`) puts a queue between the caller's audio and the provider, so a stalled provider never half-reads the caller's iterator. If the stream fails, the whole recording is re-sent to a batch transcriber.
- **Idempotent outputs.** `DashboardStore` upserts by `call_id`. `CrmWebhookSink` sends an `Idempotency-Key` header and requires https. It is only safe if the receiving CRM honours that header, which this code cannot check.
- **Logs carry no text.** `event()` (`app/observability.py`) writes JSON with ids, states, lane, cost and error class names. No `event()` call in the code passes transcript text or quotes.
- **Scale path.** The queue's docstring and `app/ports/interfaces.py` name the intended replacements: a Postgres queue adapter, a Postgres dashboard, and real STT, LLM and CRM adapters behind the existing ports.

## 3. What it does at runtime

Happy path for `python -m app.run`:

1. `run.py` turns each file or golden call into a `CleanerInput` and `submit()`s it. The same call id and words are not queued twice.
2. `Worker.drain` runs 4 claim loops. Each claim takes a 120 s lease; each job runs under a 90 s timeout.
3. The orchestrator moves to `analysing`. The pipeline runs clean, then extract, then score and objections in parallel. Compliance starts once the transcript exists.
4. Summary runs, then `validate_and_merge` (`validating`), then each sink in turn (`delivering`).
5. Final state: `completed` when the lane is green, `review` for amber or red. The worker acks both. There is no approval step or review UI yet, so `review` calls wait in the dashboard only.

| Stage | Limit | On expiry |
|---|---|---|
| Analysis (clean, extract, score, objections) | 30 s | FAILED, retryable; compliance task cancelled |
| Compliance | 12 s | No result, so the validator marks the call red |
| Summary | 12 s | No result, so red |
| Each sink delivery | 10 s | FAILED, retryable |
| Whole job | 90 s | Queue `fail`, retryable; lease (120 s) is required to be longer |
| Model call | 4 s per attempt, 2 attempts, 8 s deadline | See `10-judgment.md` |
| Live STT silence | 10 s idle | Batch re-send if configured, else TranscriptionError |
| Batch STT | 120 s per attempt, 3 attempts | FAILED |

Failure paths:

- Cleaner marks the transcript unusable: `rejected`, not retried.
- Analysis yields no transcript and the cleaner did not reject: `failed`, retryable.
- A sink raises: `failed`. Sinks that already wrote are rewritten on retry, which is safe because they are idempotent.
- Worker exception: `job_crashed` event, then retry. A lease that expires on the last attempt goes dead with "lease expired".
- Bad payload: dead at once, not retried.
- Retries back off 5 s, then 10 s. The third failure is dead. `run.py` exits 1 if any job is dead. `requeue_dead` exists but nothing calls it.
- Model routes: if one fails, the next is tried. If all fail, a PortError is raised and the agent returns a degraded, rules-only result. `run.py` passes no `llm`, so this path is not reached from the CLI.

Latency and cost: one local run of `python -m app.run --golden dev` (15 calls, rules only) gave 14 green and 1 red (`review`), model cost `$0.00000`, and average per-agent latency of 0 to 1 ms. This is one machine and rules only. No real model is wired, so real latency and cost are not measured.

Stored where:

- Queue: table `jobs` in SQLite. `run.py` uses an in-memory database, so the queue is gone when the run ends.
- Dashboard: SQLite at `--db` (default in memory), tables `reports` and `runs`. `runs` holds per-agent metadata, not outputs.
- HTML: written to the `--html` path, overwritten each run.
- Logs: logger `callanalyser`, printed only with `--verbose`.

Limits (as built):

- No real LLM, speech-to-text or CRM adapter is wired. Ports and fakes only. The CLI runs offline on rules.
- The queue and dashboard are SQLite, not Postgres.
- The orchestrator is a plain state machine, not LangGraph.
- `process_audio` has no entry point. `run.py` takes transcript files only and does not mask them; it trusts the file's masked flag, which defaults to true.
- `CrmWebhookSink` exists, but `run.py` does not add it.

## Tests that prove it

Tests are in `tests/platform`, plus the streaming STT tests in `tests/judgment/test_stream.py`. Run `python -m pytest tests/platform`. `test_state.py` needs `hypothesis` (in the `dev` extra).

| Claim | Test file | Examples |
|---|---|---|
| Only listed state transitions are legal; terminal states have no exits | `tests/platform/test_state.py` | `test_skipping_validation_is_illegal` (not run, see above) |
| Queue: publish dedupes, leased claim, token-checked ack, backoff, dead after max attempts, requeue, lease expiry | `tests/platform/test_queue.py` | `test_stale_worker_cannot_ack_after_its_lease_expired_and_was_reclaimed`, `test_dead_after_max_attempts`, `test_requeue_dead_gives_the_job_a_fresh_budget` |
| Worker and orchestrator with the real wiring from `app.run.build`: green path, no double queueing, unusable transcript rejected, sink retry, crashing compliance turns red but still delivers, timeouts, lease must outlive job | `tests/platform/test_worker_orchestrator.py` | `test_crashing_compliance_agent_turns_the_call_red_but_still_delivers`, `test_worker_refuses_a_lease_shorter_than_its_job_timeout` |
| Model wrapper: fallback on error or hang, open breaker skipped, cost from price table, no restart after the first chunk | `tests/platform/test_llm.py` | `test_stream_never_restarts_a_half_sent_answer_on_another_model`, `test_falls_back_when_a_route_hangs_past_its_timeout` |
| Streaming STT: partials not segments, masked, low confidence marked, batch fallback on error or stall | `tests/judgment/test_stream.py` | `test_stall_hits_idle_timeout_then_falls_back_to_batch_with_all_audio` |
| Outputs: dashboard idempotent and escaped; CRM payload hides a red summary and carries no transcript or quotes; webhook rejects http and classifies retries | `tests/platform/test_output.py` | `test_payload_never_contains_transcript_text_or_quotes`, `test_webhook_rejects_plain_http` |
| Retry, backoff, deadline and circuit breaker (the breaker `FallbackLLM` keeps per route) | `tests/agents/test_runtime.py` | `test_breaker_opens_then_half_opens` |
| Pipeline answers when the model is down; a crashing agent does not discard the others | `tests/agents/test_pipeline.py` | `test_model_outage_everywhere_degrades_but_still_answers_and_escalates` |
| Merged report and other result schemas match the committed JSON | `tests/contracts/test_schema_drift.py` | — |

Not covered by any test: `process_audio` (no caller in code or tests), `Worker.run_forever`, `app/observability.py` log content (no test checks that logs omit text), and `run.py`'s `main()` (tests use `build` and `to_input` only). `run.py` is checked by the manual golden run above.
