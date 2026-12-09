"""'I think my answer was right': students flag a field they believe was graded wrongly.

Each flag is one line of JSON in a file the teacher reviews. When the teacher agrees, they add the
student's wording as a synonym in cases.json, so the next student with the same answer is not marked down.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

FLAG_PATH = Path(os.getenv("VAIDYA_FLAG_PATH", "flags.jsonl"))
MAX_TEXT = 600  # characters kept from the student's answer and reason


def record_flag(case_id: str, field: str, field_label: str, answer: str, score: float, reason: str = "",
                path: Path | None = None) -> dict:
    """Append one flag and return it. Never raises on a write error: a failed log must not stop a class."""
    flag = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "case": case_id,
        "field": field,
        "field_label": field_label,
        "answer": (answer or "").strip()[:MAX_TEXT],
        "score": round(float(score), 3),
        "reason": (reason or "").strip()[:MAX_TEXT],
        "status": "to review",
    }
    try:
        target = path or FLAG_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8") as f:
            f.write(json.dumps(flag, ensure_ascii=False) + "\n")
    except OSError:
        flag["status"] = "not saved"
    return flag


def load_flags(path: Path | None = None) -> list[dict]:
    target = path or FLAG_PATH
    if not target.exists():
        return []
    flags = []
    for line in target.read_text(encoding="utf-8").splitlines():
        try:
            flags.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return flags


def _cell(text: str) -> str:
    return (text or "-").replace("|", "/").replace("\n", " ")


def render_flags(flags: list[dict], case_titles: dict[str, str] | None = None, limit: int = 20) -> str:
    """Teacher's view: the newest flags first."""
    if not flags:
        return "_No answers flagged yet._"
    titles = case_titles or {}
    rows = ["| When (UTC) | Case | Field | Student's answer | Score given | Student's reason |",
            "| --- | --- | --- | --- | --- | --- |"]
    for f in list(reversed(flags))[:limit]:
        rows.append(f"| {f['time'][:16].replace('T', ' ')} | {_cell(titles.get(f['case'], f['case']))} | "
                    f"{_cell(f['field_label'])} | {_cell(f['answer'])} | {round(f['score'] * 100)}% | "
                    f"{_cell(f['reason'])} |")
    return "\n".join(rows)
