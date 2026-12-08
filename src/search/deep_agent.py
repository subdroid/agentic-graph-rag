"""
Deep agent (LangGraph). Runs when the search agent found nothing.

    START -> extract_entities --(one branch per entity, in parallel)--> lookup --> END

extract_entities : LLM does an NER-style scan of the question and returns the named entities.
lookup           : a plain DuckDuckGo search on each entity, all running in parallel.

Every step is appended to memory.md.
"""

from __future__ import annotations

import asyncio
import json
import operator
import os
import sys
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from prompts import load_prompt  # noqa: E402
from search.search_agent import ask_llm_for_json, has_content, log  # noqa: E402
from search.search_web import DuckDuckGoSearch, search_duck_duck_go  # noqa: E402


class DeepState(TypedDict, total=False):
    question: str
    entities: list[str]
    # Each parallel branch appends its finding; operator.add merges the lists.
    findings: Annotated[list[dict], operator.add]


async def extract_entities(state: DeepState) -> dict:
    data = await ask_llm_for_json(load_prompt("ner").format(question=state["question"]))
    entities = list(dict.fromkeys(e.strip() for e in data["entities"] if e.strip()))  # dedupe, keep order
    log("deep | extract_entities", {"question": state["question"], "entities": entities})
    return {"entities": entities}


def fan_out(state: DeepState) -> list[Send]:
    """One Send per entity -> LangGraph runs all the `lookup` branches in parallel."""
    return [Send("lookup", {"entity": e}) for e in state["entities"]]


async def lookup(state: dict) -> dict:
    entity = state["entity"]
    result = await asyncio.to_thread(search_duck_duck_go, DuckDuckGoSearch(query=entity))
    log(f"deep | lookup | '{entity}'", {"has_content": has_content(result)})
    return {"findings": [{"entity": entity, "has_content": has_content(result), "result": result}]}


graph = StateGraph(DeepState)
graph.add_node("extract_entities", extract_entities)
graph.add_node("lookup", lookup)
graph.add_edge(START, "extract_entities")
graph.add_conditional_edges("extract_entities", fan_out, ["lookup"])
graph.add_edge("lookup", END)
agent = graph.compile()


async def deep_agent(question: str) -> dict:
    log("deep | start", {"question": question})
    final = await agent.ainvoke({"question": question})
    return {"entities": final["entities"], "findings": final.get("findings", [])}  # no entities -> no findings


if __name__ == "__main__":
    out = asyncio.run(deep_agent("Is Alice Huang related to Jenson Huang?"))
    print("entities:", out["entities"])
    for f in out["findings"]:
        print(f"  {f['entity']!r}: has_content={f['has_content']}")
