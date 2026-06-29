"""FastAPI server — wraps the LangGraph agent and streams SSE events per node.

SSE event shape:
    { node: string, status: "running"|"done", input?: any, output: any, timestamp: number }

Run:
    uvicorn server:app --reload --port 8000
"""

from __future__ import annotations

import json
import os
import time
from typing import AsyncGenerator

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from graph import AgentState, build_graph

load_dotenv(dotenv_path="../.env")

app = FastAPI(title="Traced Research Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

_graph = build_graph()


class AskRequest(BaseModel):
    question: str


def _initial_state(question: str) -> AgentState:
    return {
        "question": question,
        "search_queries": [],
        "chunks": [],
        "reranked_chunks": [],
        "answer": "",
        "citations": [],
        "critique_passed": False,
        "retry_count": 0,
        "trace": [],
    }


async def _stream(question: str) -> AsyncGenerator[dict, None]:
    """Run the graph and yield one SSE data frame per trace event.

    TODO (Step 3): switch to _graph.astream_events() so events arrive
    as each node runs rather than all at once after completion.
    """
    result = _graph.invoke(_initial_state(question))

    for event in result["trace"]:
        yield {"data": json.dumps(event)}

    # Final structured result so the frontend can render the answer
    yield {
        "data": json.dumps({
            "node": "__result__",
            "status": "done",
            "input": None,
            "output": {
                "answer": result["answer"],
                "citations": result["citations"],
            },
            "timestamp": time.time(),
        })
    }


@app.post("/ask")
async def ask(req: AskRequest):
    return EventSourceResponse(_stream(req.question))


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
