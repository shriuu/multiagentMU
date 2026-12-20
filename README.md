# Admissions Call Analyser (multi-agent)

A multi-agent system that reads an admissions call transcript, finds the objections a prospective student or parent raised, checks every finding against the transcript, and drafts a follow-up message for a counsellor to approve. Nothing is ever sent automatically.

Built as a portfolio project for the Masters' Union Applied AI Intern role (job description in `docs/reference/`). **Status: working offline prototype, rules only, no real model, speech-to-text or CRM wired.** All data is synthetic.

## Run it

```
python -m app.run --golden dev --html dashboard.html
```

Runs the 15 dev golden calls offline and writes the review dashboard to `dashboard.html`. Architecture notes are in [docs/system-architecture](docs/system-architecture/README.md).

## Flow

1. **Intake** – validate file or pasted text (type, size, duplicates).
2. **Transcribe and mask PII** – speech-to-text for audio; names, phones, emails and IDs replaced with tags.
3. **Call analyser** – independent finders for stated and indirect objections, plus a context reader, merged into candidates.
4. **Skeptic** – argues each candidate is wrong or mislabelled (max 2 rounds).
5. **Verifier** – every quote must match a real turn from the right speaker (max 2 retries).
6. **Lanes** – rule-based, not model confidence:
   - **Green**: exact quote, right speaker, upheld, judge says supported, no unclear audio.
   - **Amber**: fuzzy match, disputed, found only by the indirect finder, or unclear audio; a second checker moves it to green or red.
   - **Red**: failed quote, unsupported, or refund/complaint/distress; goes to a counsellor with no draft. One red blocks the whole draft.
7. **Follow-up writer** – drafts only from approved programme facts, with a fact ID on every claim; a draft checker verifies numbers, dates and promises.
8. **Counsellor approval** – accept, correct or reject each item and edit the message. Saved edits feed later evals.

## Stack

Python, LangGraph, FastAPI, Postgres, Streamlit.

## Layout

```
app/        api/ (FastAPI), ui/ (Streamlit), graph/ (LangGraph), agents/, checks/, prompts/, db/
data/       transcripts/ (20 synthetic calls), gold/ (hand labels), facts/ (approved programme facts)
evals/      accuracy and ablation scripts
tests/      unit and prompt-injection tests
docs/       design.md (full design), reference/ (job description)
```

See [docs/design.md](docs/design.md) for the flow in detail, build stages and the evaluation plan. Stages 1 to 3 come first.

## Contributing

Pick a build stage from the design doc and work in its folder; agents, checks and prompts live in separate folders to keep changes from colliding. Never commit real call data or PII.
