"""
Orchestrator (LangGraph).

Asks the search agent. If it finds nothing, the deep agent gathers facts about the named
entities and a reformulate step turns them into a better query. Repeat up to MAX_ITERATIONS
times, then a synthesis step writes the final answer from findings.md.

    START -> start_run -> search -> check --hit--------------------------+
                            ^         |                                  |
                            |        miss                                v
                            |         v                             synthesize -> END
                            |    deep_search --out of iterations-------^
                            |         |
                            +-- reformulate

findings.md (see findings.py) is wiped at the start of each run and collects everything the
agents learn: what search found, what the deep agent found, in every iteration.
"""

from __future__ import annotations

import asyncio
import os
import sys
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from llm_utils.llm_wrapper import generate_response  # noqa: E402
from orchestrator import findings as findings_md  # noqa: E402
from prompts import load_prompt  # noqa: E402
from search.deep_agent import deep_agent  # noqa: E402
from search.search_agent import ask_llm_for_json, has_content, log, log_text, search_agent, summarize  # noqa: E402

MAX_ITERATIONS = 2


class OrchestratorState(TypedDict, total=False):
    question: str  # the user's original question (never changes)
    query: str  # what we send to the search agent this iteration (reformulate rewrites it)
    iteration: int
    hit: bool  # did the search agent verify at least one answer this iteration?
    answer: str


async def start_run(state: OrchestratorState) -> dict:
    findings_md.reset(state["question"])
    return {"query": state["question"], "iteration": 0, "hit": False}


async def search(state: OrchestratorState) -> dict:
    iteration = state["iteration"] + 1
    output = await search_agent(state["query"])
    verified = [f for f in output["findings"] if f["ok"]]

    lines = [f"## Iteration {iteration}", f"Query: {state['query']}", "", "### Search agent"]
    if verified:
        lines += [f"- '{f['final_query']}': {summarize(f['result'])}" for f in verified]
    else:
        tried = [f["final_query"] for f in output["findings"]]
        lines.append(f"- Nothing verified. Queries tried: {tried}")
    findings_md.append("\n".join(lines) + "\n")

    log(
        f"orchestrator | search (iteration {iteration})",
        {"query": state["query"], "hit": bool(verified), "verified": {f["final_query"]: f["result"] for f in verified}},
    )
    return {"iteration": iteration, "hit": bool(verified)}


async def deep_search(state: OrchestratorState) -> dict:
    """Search found nothing: NER the question and look up each entity. Record it in findings.md."""
    output = await deep_agent(state["question"])
    lines = ["### Deep agent", f"Entities: {output['entities']}"]
    for f in output["findings"]:
        text = summarize(f["result"]) if has_content(f["result"]) else "(nothing found)"
        lines.append(f"- {f['entity']}: {text}")
    findings_md.append("\n".join(lines) + "\n")
    log(
        f"orchestrator | deep_search (iteration {state['iteration']})",
        {"entities": output["entities"], "findings": {f["entity"]: f["result"] for f in output["findings"]}},
    )
    return {}


async def reformulate(state: OrchestratorState) -> dict:
    prompt = load_prompt("reformulate").format(
        question=state["question"], query=state["query"], findings=findings_md.read()
    )
    query = (await ask_llm_for_json(prompt))["query"].strip()
    log(f"orchestrator | reformulate (iteration {state['iteration']})", {"old": state["query"], "new": query})
    return {"query": query}


async def synthesize(state: OrchestratorState) -> dict:
    prompt = load_prompt("synthesize").format(question=state["question"], findings=findings_md.read())
    answer = (await generate_response(prompt))["content"].strip()
    log(
        "orchestrator | final answer",
        {"question": state["question"], "iterations": state["iteration"], "hit": state["hit"], "answer": answer},
    )
    # findings.md is wiped at the start of the next run, so keep a copy of it in memory.md
    log_text(f"orchestrator | findings.md snapshot (question: {state['question']})", findings_md.read())
    return {"answer": answer}


def after_search(state: OrchestratorState) -> str:
    return "synthesize" if state["hit"] else "deep_search"


def after_deep_search(state: OrchestratorState) -> str:
    return "synthesize" if state["iteration"] >= MAX_ITERATIONS else "reformulate"


graph = StateGraph(OrchestratorState)
graph.add_node("start_run", start_run)
graph.add_node("search", search)
graph.add_node("deep_search", deep_search)
graph.add_node("reformulate", reformulate)
graph.add_node("synthesize", synthesize)

graph.add_edge(START, "start_run")
graph.add_edge("start_run", "search")
graph.add_conditional_edges("search", after_search, {"synthesize": "synthesize", "deep_search": "deep_search"})
graph.add_conditional_edges(
    "deep_search", after_deep_search, {"synthesize": "synthesize", "reformulate": "reformulate"}
)
graph.add_edge("reformulate", "search")
graph.add_edge("synthesize", END)
orchestrator = graph.compile()


async def run(question: str) -> dict:
    return None
    # return await orchestrator.ainvoke({"question": question}, {"recursion_limit": 100})


if __name__ == "__main__":
    query = input("Enter a question: ")
    out = asyncio.run(run(query))
    # out = asyncio.run(run("Is Alice Huang related to Jenson Huang?"))
    print(f"iterations: {out['iteration']}  hit: {out['hit']}\n")
    print(out["answer"])
