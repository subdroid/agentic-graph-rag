"""
findings.md: the orchestrator's scratchpad for ONE run.

reset() wipes it at the start of every run, so nothing carries over between runs.
"""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINDINGS_PATH = os.path.join(PROJECT_ROOT, "findings.md")


def reset(question: str) -> None:
    with open(FINDINGS_PATH, "w", encoding="utf-8") as f:
        f.write(f"# Findings for: {question}\n\n")


def append(text: str) -> None:
    with open(FINDINGS_PATH, "a", encoding="utf-8") as f:
        f.write(text + "\n")


def read() -> str:
    with open(FINDINGS_PATH, encoding="utf-8") as f:
        return f.read()
