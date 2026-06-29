# Traced Research Agent

Research agent with LangGraph backend, evaluation harness, Next.js frontend, and document corpus.

## Structure

```
/agent          → LangGraph backend
/eval            → eval set + scorer + results
/frontend        → Next.js app
/corpus          → source docs
```

## Setup

1. Copy environment variables:

   ```bash
   cp .env.example .env
   ```

2. Fill in API keys in `.env` (never commit real keys).

3. **Agent (Python)**

   ```bash
   cd agent
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

4. **Frontend (Node)**

   ```bash
   cd frontend
   npm install
   npm run dev
   ```

5. **Eval**

   ```bash
   cd eval
   python scorer/run.py
   ```

## Corpus

Place source documents in `/corpus`. The agent reads from this directory at runtime.
