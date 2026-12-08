"""
Versioned prompts.

Layout:  prompts/<step>/<version>.txt     e.g. prompts/plan/v1.txt

To change a prompt, add a new file (v2.txt) and bump the version in LATEST below.
Old versions stay on disk, so you can compare or roll back.
Prompts use str.format placeholders ({question}); literal braces are written {{ }}.
"""

from pathlib import Path

PROMPTS_DIR = Path(__file__).parent

# Version each step uses by default.
LATEST = {"plan": "v1", "verify": "v1", "refine": "v1", "ner": "v1", "reformulate": "v1", "synthesize": "v1"}


def load_prompt(step: str, version: str | None = None) -> str:
    version = version or LATEST[step]
    return (PROMPTS_DIR / step / f"{version}.txt").read_text(encoding="utf-8")
