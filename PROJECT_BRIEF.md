# PROJECT_BRIEF.md

## What this is
A research agent that answers questions about a Machine Learning course using its
own lecture slides as the knowledge base — with a live visualizer showing its
reasoning steps, and an eval dashboard proving (with numbers) that it actually
got more reliable as I iterated.

This is a portfolio/demo project. Priorities: correctness of the agent loop,
clarity of the reasoning trace, and a working eval suite — not production
hardening, auth, or scaling.

## Corpus
`/corpus` contains lecture slide PDFs/PPTs for the ML course (uploaded already).
Treat these as the only knowledge source for retrieval — no general web search,
the point is to test retrieval over THIS specific corpus.

## Architecture

### Backend (Python, FastAPI)
- LangGraph agent with this graph:
  1. **plan** — given the question, decide what to retrieve (e.g. which topics/
     keywords to search the corpus for)
  2. **retrieve** — embed query, search vector store (Chroma), return top-k chunks
     with source slide/page metadata
  3. **rerank** — re-rank retrieved chunks (cross-encoder or a cheap LLM call)
     for relevance to the actual question
  4. **synthesize** — draft an answer using only the re-ranked chunks, citing
     which slide(s) each claim comes from
  5. **critique** — self-check: does the answer actually cite real retrieved
     content? Does it answer the question asked? If it fails, loop back to
     **retrieve** with a revised query (max 2 retries, then return best effort
     with a flag)
  6. **final** — return answer + full trace

- Each node should emit a structured event over **Server-Sent Events (SSE)**:
  `{ node: string, status: "running" | "done", input?: any, output: any, timestamp }`
  so the frontend can render the trace live as it happens.

- Embeddings: any reasonable open embedding model or the Anthropic/OpenAI
  embeddings API, whichever is simpler to wire up — your call.

### Eval suite (`/eval`)
- `/eval/questions.json` — I will write 20-25 questions myself based on the
  slides, each with: question text, expected key points / rubric (short list
  of facts a good answer must include), and which slide(s) the answer should
  come from. **Don't generate these for me — scaffold the JSON format and I'll
  fill it in.**
- `/eval/scorer.py` — runs the agent against all questions, scores each
  response with an LLM-as-judge (Claude call comparing answer against the
  rubric, returns 0-1 score + reasoning), plus two hardcoded checks: (a) did
  the final answer cite at least one real source chunk, (b) did retrieval
  actually return non-empty results.
- Save results per run to `/eval/results/<run-name>.json` — full trace per
  question, not just the score, so I can inspect failures and replay them in
  the frontend later.
- Build this so I can run it multiple times (baseline, after-rerank-tuning,
  etc.) and keep each run's results as a separate file for comparison.

### Frontend (Next.js, single page, two views toggled by a tab)

**View 1 — Live Agent**
- Input box for a question.
- A flow diagram of the 6 graph nodes (plan → retrieve → rerank → synthesize
  → critique → final, with a visible loop-back arrow from critique to
  retrieve). As SSE events arrive, the active node highlights/animates and
  streams its output into an expandable card under that node.
- Retrieve node specifically: show the actual retrieved chunks with slide
  source metadata. Rerank node: visually show reordering if possible.
- On first load, auto-run ONE pre-selected "hero" question so visitors see it
  work immediately without typing anything.

**View 2 — Eval Dashboard**
- Loads `/eval/results/*.json` files (each = one run/iteration).
- Table of all 25 questions with score (pass/fail or 0-1) for the selected run.
- Click a question → replay its full trace using the SAME node-visualization
  component from View 1, but fed from the saved JSON instead of live SSE.
- A run selector (dropdown or toggle) to switch between iterations (e.g.
  "baseline" vs "after rerank tuning") — when switching, the same question's
  trace should visibly differ between runs.
- Small summary chart at top: overall score per run, so improvement across
  iterations is visible at a glance.

## What to build first
1. Scaffold the repo structure: `/agent`, `/eval`, `/frontend`, set up Python
   venv + requirements.txt, Next.js app in `/frontend`, `.env.example` for API
   keys.
2. Build the LangGraph agent (steps 1-6 above) as a standalone script first —
   get it working end-to-end via terminal/CLI before touching the frontend.
3. Wire up FastAPI + SSE streaming around the agent.
4. Scaffold `/eval/questions.json` format (empty, I'll fill it) and
   `/eval/scorer.py`.
5. Build the Next.js frontend, starting with View 1 (Live Agent), then View 2
   (Eval Dashboard) once I have at least one eval run's results.

Ask me before making major architecture decisions I haven't specified above
(e.g. which embedding model, exact chunking strategy for the slides) — I want
to understand and be able to explain these choices, not just have them picked
for me.