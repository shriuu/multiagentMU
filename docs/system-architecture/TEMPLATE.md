# <Feature> architecture

Standing rule (S): every feature ships with this doc. Three parts, always.

## 1. Architecture diagram
(mermaid: components, data flow, failure paths)

## 2. How it was built
Key decisions, alternatives rejected, trade-offs, what we would change at scale.

## 3. What it does at runtime
Step-by-step flow for the happy path, then retry/fallback/timeout behaviour, latency and cost numbers, what is stored where.

## Tests that prove it
Map each claim above to a test file.
