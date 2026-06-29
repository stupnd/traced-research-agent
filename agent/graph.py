"""LangGraph 6-node research agent.

Graph: plan → retrieve → rerank → synthesize → critique → final
         ↑_____________________________|  (on critique fail, max 2 retries)
"""

from __future__ import annotations

import time
from typing import TypedDict

from langgraph.graph import END, StateGraph


class Chunk(TypedDict):
    text: str
    source: str   # e.g. "Week3.pdf p.12"
    score: float


class TraceEvent(TypedDict):
    node: str
    status: str          # "running" | "done"
    input: dict | None
    output: dict
    timestamp: float


class AgentState(TypedDict):
    question: str
    search_queries: list[str]
    chunks: list[Chunk]
    reranked_chunks: list[Chunk]
    answer: str
    citations: list[str]
    critique_passed: bool
    retry_count: int
    trace: list[TraceEvent]


# ── Helpers ──────────────────────────────────────────────────────────────────

def _emit(state: AgentState, node: str, output: dict) -> None:
    state["trace"].append({
        "node": node,
        "status": "done",
        "input": None,
        "output": output,
        "timestamp": time.time(),
    })


# ── Nodes ────────────────────────────────────────────────────────────────────

def plan(state: AgentState) -> AgentState:
    """Decompose question into corpus search queries."""
    # TODO (Step 2): LLM call to extract keywords / sub-questions
    state["search_queries"] = [state["question"]]
    _emit(state, "plan", {"search_queries": state["search_queries"]})
    return state


def retrieve(state: AgentState) -> AgentState:
    """Embed queries and search Chroma; return top-k chunks with source metadata."""
    # TODO (Step 2): embed via chosen model, query Chroma, return Chunk list
    state["chunks"] = []
    _emit(state, "retrieve", {"chunks": state["chunks"]})
    return state


def rerank(state: AgentState) -> AgentState:
    """Re-rank retrieved chunks by relevance to the question."""
    # TODO (Step 2): cross-encoder or LLM-based rerank
    state["reranked_chunks"] = state["chunks"]
    _emit(state, "rerank", {"reranked_chunks": state["reranked_chunks"]})
    return state


def synthesize(state: AgentState) -> AgentState:
    """Draft an answer from the top chunks, citing which slide each claim comes from."""
    # TODO (Step 2): LLM call — answer must use ONLY reranked_chunks
    state["answer"] = ""
    state["citations"] = []
    _emit(state, "synthesize", {"answer": state["answer"], "citations": state["citations"]})
    return state


def critique(state: AgentState) -> AgentState:
    """Self-check: does the answer cite real retrieved content and address the question?"""
    # TODO (Step 2): LLM self-critique; set retry flag and revise query on failure
    passed = bool(state["answer"] and state["citations"])
    state["critique_passed"] = passed
    state["retry_count"] = state.get("retry_count", 0) + (0 if passed else 1)
    _emit(state, "critique", {"passed": passed, "retry_count": state["retry_count"]})
    return state


def final(state: AgentState) -> AgentState:
    """Package answer + full trace for the API response."""
    _emit(state, "final", {"answer": state["answer"], "citations": state["citations"]})
    return state


def _should_retry(state: AgentState) -> str:
    if not state["critique_passed"] and state["retry_count"] < 2:
        return "retrieve"
    return "final"


# ── Graph construction ───────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(AgentState)
    for fn in (plan, retrieve, rerank, synthesize, critique, final):
        g.add_node(fn.__name__, fn)

    g.set_entry_point("plan")
    g.add_edge("plan", "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_edge("rerank", "synthesize")
    g.add_edge("synthesize", "critique")
    g.add_conditional_edges(
        "critique",
        _should_retry,
        {"retrieve": "retrieve", "final": "final"},
    )
    g.add_edge("final", END)
    return g.compile()


if __name__ == "__main__":
    import json

    app = build_graph()
    result = app.invoke({
        "question": "What is supervised learning?",
        "search_queries": [],
        "chunks": [],
        "reranked_chunks": [],
        "answer": "",
        "citations": [],
        "critique_passed": False,
        "retry_count": 0,
        "trace": [],
    })
    print(json.dumps(result["trace"], indent=2))
