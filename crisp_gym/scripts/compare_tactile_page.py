"""The page of compare_tactile.py: its summary JSON turned into one self-contained HTML file.

numpy-free; the template beside this file (compare_tactile_page.html) holds the
styles and the script that draws every chart from the embedded summary, so the
same page opens from disk on the GPU PC and publishes as an artifact
(`standalone=False`: the content without <html>/<head>/<body>). The summary is
written compact so it can be pasted back from a terminal; `load_summary`
also accepts a paste whose lines the terminal wrapped. Tests:
tests/test_compare_tactile.py.
"""

from __future__ import annotations

import json
from pathlib import Path

TEMPLATE = Path(__file__).with_name("compare_tactile_page.html")
PLACEHOLDER = "/*SUMMARY*/null"
KEYS = ("version", "shape", "datasets", "skins", "ratios", "contacts", "gripper", "overlap")


def dumps(summary: dict) -> str:
    """Compact JSON, no spaces outside strings."""
    return json.dumps(summary, separators=(",", ":"), allow_nan=False)


def load_summary(text: str) -> dict:
    """A summary from its JSON, or from a paste whose lines a terminal broke."""
    try:
        summary = json.loads(text)
    except json.JSONDecodeError:
        summary = json.loads("".join(text.split()))
    missing = [k for k in KEYS if k not in summary]
    if missing or summary["version"] != 1:
        raise ValueError(f"not a compare_tactile summary (missing {', '.join(missing) or 'v1'})")
    return summary


def render(summary: dict, standalone: bool = True) -> str:
    """The page. `standalone` wraps it in a full document for opening from disk."""
    data = dumps(summary).replace("</", "<\\/")  # never closes the script tag early
    body = TEMPLATE.read_text().replace(PLACEHOLDER, data)
    if not standalone:
        return body
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        f"</head>\n<body>\n{body}\n</body>\n</html>\n"
    )
