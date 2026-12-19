# System overview: Person A pipeline

This is the one-page picture of how the pieces in this folder fit together. Each box links to its detailed doc. Person B's parts (orchestrator/queue, compliance checker, summary writer, validator/merger) consume the same contracts and are not covered here.

## Diagram

```mermaid
flowchart TB
  IN[Raw transcript<br/>masked, Hinglish-aware] --> CL

  subgraph Pipeline["PersonAPipeline (app/agents/pipeline.py)"]
    CL["cleaner<br/>03"] --> EX["extractor<br/>04"]
    EX --> SC["scorer<br/>05"]
    EX --> OB["objections<br/>06"]
  end

  CT["contracts<br/>01: strict JSON schemas,<br/>AgentResult envelope"] -. typed I/O for every agent .-> Pipeline
  PT{{"ports<br/>02: LLM, STT, Embedder, VectorStore,<br/>LeadStore, ResultCache, Queue, Clock,<br/>AnalyticsSource"}} -. all external deps .-> Pipeline
  PT -. fakes now, real adapters later .-> RT[Anthropic, STT, pgvector,<br/>Postgres/CRM, Redis, SQS]

  MEM[("memory<br/>07: working memory per call,<br/>per-lead profile, episodic recall")] <--> Pipeline
  AN[(Analytics: email clicks,<br/>web visits, sessions)] --> SC

  Pipeline --> OUT["CallAnalysis<br/>cleaned transcript, lead facts,<br/>intent and lead score, objections"]
  OUT --> B[Person B: compliance, summary,<br/>validator/merger, output]

  GS["golden set + eval harness<br/>08: 15 dev, 5 locked held-out"] -. measures .-> Pipeline
```

## Reading the diagram
- **Order of work.** The cleaner runs first. If its output is not usable the pipeline stops with a plain reason. The extractor then runs, and the scorer and objection detector use its facts. Memory for the lead is loaded concurrently with cleaning and written back at the end from verified results only.
- **Contracts (01)** fix the shape of every agent's input and output, so the two people's code meets at a schema, not at an implementation.
- **Ports (02)** keep every external tool behind an interface. Agents and memory are pure logic, tests use fakes with fault injection, and real tools are wired after the agents are built.
- **Memory (07)** has three layers: working memory inside one call, a long-term profile per lead, and an episodic vector index for recall of past calls.
- **Evals (08)** measure the agents against a 20-call golden set. The 5 held-out calls are locked by a hash and never tuned on.
- Hinglish (Roman, Devanagari, numerals, negation) is handled in every agent, tests and golden set.

## Reading order
See [README.md](README.md).
