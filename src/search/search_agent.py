"""
Search agent (LangGraph).

    START -> plan --(one branch per sub-query, in parallel)--> research --> END

plan     : LLM breaks the question into short keyword queries.
research : for EACH query, run its own loop of up to MAX_ROUNDS rounds:

               search -> verify --ok / out of rounds--> done
                 ^         |
                 +- refine-+   (refine rewrites the query using verify's feedback)

Every step is appended to memory.md so you can follow each query's loop.
"""

from __future__ import annotations

import asyncio
import json
import operator
import os
import re
import sys
from datetime import datetime, timezone
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from llm_utils.llm_wrapper import generate_response  # noqa: E402
from prompts import load_prompt  # noqa: E402
from search.search_web import DuckDuckGoSearch, search_duck_duck_go  # noqa: E402

MAX_ROUNDS = 5
MEMORY_PATH = os.path.join(PROJECT_ROOT, "memory.md")


# --- Helpers ------------------------------------------------------------------


def log(step: str, data: dict) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(MEMORY_PATH, "a", encoding="utf-8") as f:
        f.write(f"## {stamp} | {step}\n\n```json\n{json.dumps(data, indent=2, ensure_ascii=False)}\n```\n\n")


def log_text(step: str, text: str) -> None:
    """Like log(), but for a block of markdown instead of JSON."""
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(MEMORY_PATH, "a", encoding="utf-8") as f:
        f.write(f"## {stamp} | {step}\n\n```markdown\n{text}\n```\n\n")


async def ask_llm_for_json(prompt: str, attempts: int = 3) -> dict:
    """Ask the LLM for JSON. If it returns invalid JSON, tell it the error and ask again."""
    for attempt in range(1, attempts + 1):
        text = (await generate_response(prompt))["content"]
        fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)  # strip ```json fences if present
        try:
            return json.loads(fence.group(1) if fence else text)
        except json.JSONDecodeError as e:
            log(f"invalid json (attempt {attempt})", {"raw": text, "error": str(e)})
            if attempt == attempts:
                raise
            # temperature is 0, so resending the same prompt would give the same bad output
            prompt += f"\n\nYour previous reply was not valid JSON ({e}):\n{text}\nReturn ONLY valid JSON."


def has_content(result: dict) -> bool:
    return any((result.get(k) or "").strip() for k in ("AbstractText", "Answer", "Definition")) or bool(
        result.get("RelatedTopics")
    )


def summarize(result: dict) -> str:
    """The useful bits of a DDG response, short enough to put in a prompt."""
    parts = {k: result[k] for k in ("AbstractText", "Answer", "Definition") if result.get(k)}
    related = [t["Text"] for t in result.get("RelatedTopics", []) if "Text" in t][:5]
    if related:
        parts["RelatedTopics"] = related
    return json.dumps(parts, ensure_ascii=False) if parts else "(empty)"


# =============================================================================
# Inner graph: the search -> verify -> refine loop for ONE sub-query
# =============================================================================


class QueryState(TypedDict, total=False):
    question: str  # the original user question
    query: str  # the current query (refine rewrites it)
    round: int
    result: dict  # latest DDG response
    ok: bool
    feedback: str


async def search(state: QueryState) -> dict:
    round_num = state.get("round", 0) + 1
    result = await asyncio.to_thread(search_duck_duck_go, DuckDuckGoSearch(query=state["query"]))
    log(f"search | '{state['query']}' | round {round_num}", {"has_content": has_content(result)})
    return {"round": round_num, "result": result}


async def verify(state: QueryState) -> dict:
    if not has_content(state["result"]):  # nothing to judge, skip the LLM call
        ok, feedback = False, "The query returned nothing. Try broader or simpler keywords."
    else:
        prompt = load_prompt("verify").format(
            question=state["question"], query=state["query"], results=summarize(state["result"])
        )
        data = await ask_llm_for_json(prompt)
        ok, feedback = bool(data["ok"]), data.get("feedback", "")
    log(f"verify | '{state['query']}' | round {state['round']}", {"ok": ok, "feedback": feedback})
    return {"ok": ok, "feedback": feedback}


async def refine(state: QueryState) -> dict:
    prompt = load_prompt("refine").format(
        question=state["question"], query=state["query"], feedback=state["feedback"]
    )
    new_query = (await ask_llm_for_json(prompt))["query"].strip()
    log(f"refine | round {state['round']}", {"old": state["query"], "new": new_query})
    return {"query": new_query}


def after_verify(state: QueryState) -> str:
    return "done" if state["ok"] or state["round"] >= MAX_ROUNDS else "retry"


query_graph = StateGraph(QueryState)
query_graph.add_node("search", search)
query_graph.add_node("verify", verify)
query_graph.add_node("refine", refine)
query_graph.add_edge(START, "search")
query_graph.add_edge("search", "verify")
query_graph.add_conditional_edges("verify", after_verify, {"done": END, "retry": "refine"})
query_graph.add_edge("refine", "search")
query_loop = query_graph.compile()
query_png = query_loop.get_graph().draw_mermaid_png()
with open("query_loop_graph.png", "wb") as f:
    f.write(query_png)

# =============================================================================
# Outer graph: plan, then fan out one query_loop per sub-query
# =============================================================================


class AgentState(TypedDict, total=False):
    question: str
    queries: list[str]
    # Each parallel branch appends its finding; operator.add merges the lists.
    findings: Annotated[list[dict], operator.add]


async def plan(state: AgentState) -> dict:
    data = await ask_llm_for_json(load_prompt("plan").format(question=state["question"]))
    queries = [q.strip() for q in data["queries"] if q.strip()]
    log("plan", {"question": state["question"], "queries": queries})
    return {"queries": queries}


def fan_out(state: AgentState) -> list[Send]:
    """One Send per sub-query -> LangGraph runs all the `research` branches in parallel."""
    return [Send("research", {"question": state["question"], "query": q}) for q in state["queries"]]


async def research(state: QueryState) -> dict:
    final = await query_loop.ainvoke(state)
    return {
        "findings": [
            {
                "original_query": state["query"],
                "final_query": final["query"],
                "ok": final["ok"],
                "rounds": final["round"],
                "result": final["result"],
            }
        ]
    }


graph = StateGraph(AgentState)
graph.add_node("plan", plan)
graph.add_node("research", research)
graph.add_edge(START, "plan")
graph.add_conditional_edges("plan", fan_out, ["research"])
graph.add_edge("research", END)
graph.add_edge("plan", END)
agent = graph.compile()

png = agent.get_graph().draw_mermaid_png()
with open("search_agent_graph.png", "wb") as f:
    f.write(png)


async def search_agent(question: str) -> dict:
    log("start", {"question": question})
    return await agent.ainvoke({"question": question})


if __name__ == "__main__":
    out = asyncio.run(search_agent("Is Alice Huang related to Jenson Huang?"))
    print("queries:", out["queries"])
    for f in out["findings"]:
        print(f"  {f['original_query']!r} -> {f['final_query']!r}  ok={f['ok']} rounds={f['rounds']}")
