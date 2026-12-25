"""Tracing and persistent logging of agent steps for debugging and review."""

import json
from pathlib import Path

TRACE_EVENTS: list[dict] = []


def log_event(event_type: str, payload: dict) -> None:
    """Append an event with its type and payload to the in-memory trace."""
    TRACE_EVENTS.append({"type": event_type, "payload": payload})


def save_trace(path: str) -> None:
    """Write the in-memory trace to path as JSONL, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for event in TRACE_EVENTS:
            handle.write(json.dumps(event) + "\n")


def clear_trace() -> None:
    """Remove every event from the in-memory trace."""
    TRACE_EVENTS.clear()
