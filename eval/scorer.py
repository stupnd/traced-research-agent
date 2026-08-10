"""Eval runner — runs the agent against all questions and scores answers.

Usage:
    python scorer.py --run baseline
    python scorer.py --run after-rerank --questions questions.json

Requires the FastAPI server to be running (uvicorn agent/server:app --port 8000).
Each run's full results are saved to eval/results/<run-name>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

AGENT_URL = os.getenv("AGENT_URL", "http://localhost:8000/query")
QUESTIONS_FILE = Path(__file__).parent / "questions.json"
RESULTS_DIR = Path(__file__).parent / "results"


# ── Data loading ──────────────────────────────────────────────────────────────

def load_questions(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    qs = [q for q in data["questions"] if q.get("question")]
    if not qs:
        raise ValueError(
            f"No questions with content found in {path}.\n"
            "Fill in the 'question' fields first."
        )
    return qs


# ── Agent call ────────────────────────────────────────────────────────────────

def run_agent(question: str) -> dict:
    """POST to the agent server and collect all SSE events into a trace list."""
    trace: list[dict] = []
    result_event: dict | None = None

    with httpx.Client(timeout=120) as client:
        with client.stream("POST", AGENT_URL, json={"question": question}) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:].strip())
                if event.get("node") == "__result__":
                    result_event = event
                else:
                    trace.append(event)

    answer = result_event["output"]["answer"] if result_event else ""
    citations = result_event["output"].get("citations", []) if result_event else []
    retrieve_event = next((e for e in trace if e.get("node") == "retriever"), None)
    chunks = retrieve_event["output"].get("sources", []) if retrieve_event else []

    return {
        "answer": answer,
        "citations": citations,
        "chunks": chunks,
        "trace": trace,
    }


# ── Hardcoded checks ──────────────────────────────────────────────────────────

def check_has_citation(agent_result: dict) -> bool:
    """(a) Did the final answer cite at least one real source chunk?"""
    return len(agent_result["citations"]) > 0


def check_retrieval_non_empty(agent_result: dict) -> bool:
    """(b) Did retrieval return at least one chunk?"""
    return len(agent_result["chunks"]) > 0


# ── LLM-as-judge ─────────────────────────────────────────────────────────────

def llm_judge(question: str, rubric: list[str], answer: str) -> dict:
    """Call an LLM to score the answer 0.0–1.0 against the rubric."""
    from langchain_groq import ChatGroq
    from langchain_core.messages import HumanMessage

    prompt = (
        "You are an evaluator for a machine learning course Q&A system.\n\n"
        f"Question: {question}\n\n"
        "Rubric (key facts a correct answer must cover):\n"
        f"{json.dumps(rubric, indent=2)}\n\n"
        f"Student answer:\n{answer}\n\n"
        "Score 0.0–1.0 based on how many rubric points are covered correctly "
        "and completely. Partial credit is fine.\n"
        'Reply with JSON only: {"score": <float>, "reasoning": "<one sentence>"}'
    )
    llm = ChatGroq(model="llama-3.3-70b-versatile", max_tokens=256)
    response = llm.invoke([HumanMessage(content=prompt)])
    return json.loads(response.content)


# ── Main eval loop ────────────────────────────────────────────────────────────

def run_eval(run_name: str, questions_path: Path) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    questions = load_questions(questions_path)
    results = []

    print(f"Running eval '{run_name}' — {len(questions)} questions\n")
    for q in questions:
        print(f"  [{q['id']}] {q['question'][:70]}...")
        t0 = time.time()

        try:
            agent_result = run_agent(q["question"])
        except Exception as exc:
            print(f"         ERROR: {exc}")
            results.append({
                "id": q["id"],
                "question": q["question"],
                "error": str(exc),
                "score": 0.0,
            })
            continue

        elapsed = round(time.time() - t0, 2)
        judge = llm_judge(q["question"], q["rubric"], agent_result["answer"])
        has_cite = check_has_citation(agent_result)
        has_retrieval = check_retrieval_non_empty(agent_result)

        print(
            f"         score={judge['score']:.2f}  "
            f"cite={has_cite}  retrieval={has_retrieval}  "
            f"({elapsed}s)"
        )

        results.append({
            "id": q["id"],
            "question": q["question"],
            "rubric": q["rubric"],
            "source_slides": q.get("source_slides", []),
            "answer": agent_result["answer"],
            "citations": agent_result["citations"],
            "score": judge["score"],
            "judge_reasoning": judge["reasoning"],
            "check_has_citation": has_cite,
            "check_retrieval_non_empty": has_retrieval,
            "elapsed_s": elapsed,
            "trace": agent_result["trace"],
        })

    scored = [r for r in results if "score" in r and "error" not in r]
    mean_score = round(sum(r["score"] for r in scored) / len(scored), 3) if scored else 0.0

    output = {
        "run_name": run_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question_count": len(results),
        "mean_score": mean_score,
        "results": results,
    }

    out_path = RESULTS_DIR / f"{run_name}.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\nSaved → {out_path}  (mean score: {mean_score})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Name for this eval run, e.g. 'baseline'")
    parser.add_argument("--questions", default=str(QUESTIONS_FILE), type=Path)
    args = parser.parse_args()
    run_eval(args.run, args.questions)
