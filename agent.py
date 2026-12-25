"""Core agent loop that plans and executes autonomous research steps."""

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import stop
import tools
import trace
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from state import ResearchState

MODEL_PRIMARY = "gemini-3.5-flash-lite"
MODEL_FALLBACK = "gemini-3.8-flash"
RETRY_WAITS = (5, 15, 30, 60)
LONG_RETRY_DELAY_SECONDS = 60.0

SYSTEM_INSTRUCTION = """\
You are an autonomous research agent. Research the user's goal by planning your own searches and building an evidence-backed set of notes.

Rules:
- Plan your own searches. Use `search` to discover sources, then `read_page` to read the ones worth citing.
- Read a source with `read_page` before citing it. Only cite URLs you have actually read; never invent or guess URLs.
- Record every claim with `add_note`, passing the claim, the exact source_url it came from, and evidence: a short verbatim phrase (under 25 words) copied exactly from a read_page result for that URL.
- A claim without evidence must not be recorded.
- A claim must say only what its evidence quote says. Do not add facts, numbers, or benefits that are not in the quote, even if you know them to be true. If a source covers only part of a topic, record only that part.
- Call `finish` once you have at least 3 distinct sources read and recorded.
"""

_FUNCTION_DECLARATIONS = [
    types.FunctionDeclaration(
        name="search",
        description=(
            "Search the web with DuckDuckGo. Returns a list of results, each with "
            "title, url, and snippet."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "query": types.Schema(
                    type=types.Type.STRING,
                    description="The search query.",
                ),
                "max_results": types.Schema(
                    type=types.Type.INTEGER,
                    description="Maximum number of results to return (default 5).",
                ),
            },
            required=["query"],
        ),
    ),
    types.FunctionDeclaration(
        name="read_page",
        description=(
            "Fetch a web page and return its title and cleaned body text. "
            "Read a page before citing it."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "url": types.Schema(
                    type=types.Type.STRING,
                    description="The full http(s) URL of the page to read.",
                ),
            },
            required=["url"],
        ),
    ),
    types.FunctionDeclaration(
        name="add_note",
        description=(
            "Record a claim taken from a source you have read, together with "
            "the source URL that supports it and a short verbatim phrase copied "
            "exactly from that source. The claim must be a paraphrase that is "
            "fully contained in the evidence. Keep the claim as short as possible."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "claim": types.Schema(
                    type=types.Type.STRING,
                    description="The claim or finding to record.",
                ),
                "source_url": types.Schema(
                    type=types.Type.STRING,
                    description="URL of the source that supports the claim.",
                ),
                "evidence": types.Schema(
                    type=types.Type.STRING,
                    description=(
                        "A short verbatim phrase (under 25 words) copied exactly "
                        "from the read_page result for source_url that supports "
                        "the claim."
                    ),
                ),
            },
            required=["claim", "source_url", "evidence"],
        ),
    ),
    types.FunctionDeclaration(
        name="finish",
        description=(
            "Signal that research is complete. Call this once you have read "
            "at least 3 distinct sources and recorded their claims."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "reason": types.Schema(
                    type=types.Type.STRING,
                    description="Why the research is complete.",
                ),
            },
            required=["reason"],
        ),
    ),
]


def _run_tool(name: str, args: dict, state: ResearchState) -> dict:
    """Execute one tool call from the model and return a JSON-ready result dict."""
    if name == "search":
        query = str(args.get("query", ""))
        try:
            max_results = int(args.get("max_results", 5))
        except (TypeError, ValueError):
            max_results = 5
        state.queries_run.append(query)
        return {"results": tools.search(query, max_results=max_results)}
    if name == "read_page":
        page = tools.read_page(str(args.get("url", "")))
        if "error" not in page:
            state.add_source(page["url"], page.get("title", ""), page.get("text", ""))
        return page
    if name == "add_note":
        state.notes.append(
            {
                "claim": str(args.get("claim", "")),
                "source_url": str(args.get("source_url", "")),
                "evidence": str(args.get("evidence", "")),
            }
        )
        return {"status": "recorded"}
    if name == "finish":
        return {"status": "finished", "reason": str(args.get("reason", ""))}
    return {"error": f"unknown tool: {name}"}


_RETRY_DELAY_PATTERN = re.compile(
    r"""["']?retry_?delay["']?\s*[:=]\s*["']?([0-9]+(?:\.[0-9]+)?)\s*s\b""",
    re.IGNORECASE,
)


def _parse_retry_delay(value: object) -> float | None:
    """Convert a retryDelay value to seconds, or None if it is unparseable."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        seconds = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith(("s", "S")):
            text = text[:-1].strip()
        try:
            seconds = float(text)
        except ValueError:
            return None
    elif isinstance(value, dict):
        try:
            seconds = float(value.get("seconds", 0)) + float(
                value.get("nanos", 0)
            ) / 1_000_000_000
        except (TypeError, ValueError):
            return None
    else:
        return None
    if not 0 <= seconds < float("inf"):
        return None
    return seconds


def _find_retry_delay(value: object) -> float | None:
    """Search an error body for a retryDelay field and return its seconds."""
    if isinstance(value, dict):
        for key in ("retryDelay", "retry_delay"):
            if key in value:
                seconds = _parse_retry_delay(value[key])
                if seconds is not None:
                    return seconds
        for nested in value.values():
            seconds = _find_retry_delay(nested)
            if seconds is not None:
                return seconds
    elif isinstance(value, (list, tuple)):
        for item in value:
            seconds = _find_retry_delay(item)
            if seconds is not None:
                return seconds
    elif isinstance(value, str):
        text = value.strip()
        if text.startswith(("{", "[")):
            try:
                parsed = json.loads(text)
            except ValueError:
                return None
            return _find_retry_delay(parsed)
    return None


def _retry_delay_seconds(exc: Exception) -> float | None:
    """Extract retryDelay seconds from an exception's error body, if present."""
    for attr in ("details", "response_json"):
        body = getattr(exc, attr, None)
        if body is not None:
            seconds = _find_retry_delay(body)
            if seconds is not None:
                return seconds
    match = _RETRY_DELAY_PATTERN.search(str(exc))
    if match:
        return _parse_retry_delay(match.group(1))
    return None


def _is_long_wait_429(exc: Exception) -> bool:
    """Return True for 429 errors that should fail over without retrying."""
    if not (isinstance(exc, errors.ClientError) and exc.code == 429):
        return False
    delay = _retry_delay_seconds(exc)
    return delay is None or delay >= LONG_RETRY_DELAY_SECONDS


def _is_transient_error(exc: Exception) -> bool:
    """Return True for Gemini errors that should use the retry schedule."""
    if isinstance(exc, errors.ServerError) and exc.code in (500, 503):
        return True
    if isinstance(exc, errors.ClientError) and exc.code == 429:
        return not _is_long_wait_429(exc)
    return False


def _short_error_text(exc: Exception) -> str:
    """Return a compact single-line ASCII description of an error for traces."""
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    text = text.encode("ascii", "replace").decode("ascii")
    if len(text) > 200:
        return text[:197] + "..."
    return text


def _log_failover(model: str, next_model: str, exc: Exception) -> None:
    trace.log_event(
        "failover",
        {"from": model, "to": next_model, "reason": _short_error_text(exc)},
    )


def call_model(
    client: genai.Client,
    contents: list[types.Content],
    config: types.GenerateContentConfig,
) -> tuple[types.GenerateContentResponse, str]:
    """Call Gemini with retries on transient errors and model failover.

    Tries MODEL_PRIMARY first, then MODEL_FALLBACK. Long-wait 429 errors fail
    over immediately; retryable 500/503 and short 429 errors use RETRY_WAITS.
    Returns the response and the model that produced it, and re-raises the
    last exception if both models fail.
    """
    models = (MODEL_PRIMARY, MODEL_FALLBACK)
    last_error: Exception | None = None
    for model_index, model in enumerate(models):
        next_model = (
            models[model_index + 1] if model_index + 1 < len(models) else None
        )
        for attempt in range(len(RETRY_WAITS) + 1):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                return response, model
            except Exception as exc:
                if _is_long_wait_429(exc):
                    last_error = exc
                    if next_model is not None:
                        _log_failover(model, next_model, exc)
                    break
                if not _is_transient_error(exc):
                    raise
                last_error = exc
                if attempt == len(RETRY_WAITS):
                    if next_model is not None:
                        _log_failover(model, next_model, exc)
                    break
                wait = RETRY_WAITS[attempt]
                trace.log_event(
                    "retry",
                    {
                        "model": model,
                        "attempt": attempt + 1,
                        "wait_seconds": wait,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
                time.sleep(wait)
    if last_error is None:
        raise RuntimeError("model call failed without an error")
    raise last_error


def run_agent(goal: str, max_steps: int = 12) -> ResearchState:
    """Run the research loop until stop.should_stop reports a reason."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    client = genai.Client(api_key=api_key)

    state = ResearchState(goal=goal)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[types.Tool(function_declarations=_FUNCTION_DECLARATIONS)],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=goal)])
    ]

    model_finished = False
    try:
        trace.log_event("goal", {"goal": goal})
        while True:
            stopped, reason = stop.should_stop(state, max_steps, model_finished)
            if stopped:
                state.stop_reason = reason
                trace.log_event(
                    "stop",
                    {
                        "reason": reason,
                        "steps": state.steps,
                        "sources": len(state.sources),
                        "notes": len(state.notes),
                    },
                )
                break

            response, model_used = call_model(client, contents, config)
            model_content = (
                response.candidates[0].content if response.candidates else None
            )
            function_calls = response.function_calls or []
            model_text = ""
            if model_content is not None and model_content.parts:
                model_text = "".join(
                    part.text for part in model_content.parts if part.text
                )
            trace.log_event(
                "model_response",
                {
                    "model": model_used,
                    "text": model_text,
                    "function_calls": [
                        {"name": call.name, "args": dict(call.args or {})}
                        for call in function_calls
                    ],
                },
            )

            if model_content is not None:
                contents.append(model_content)

            if not function_calls:
                state.steps += 1
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    f"You have {len(state.sources)} sources and "
                                    f"{len(state.notes)} notes. Continue researching "
                                    "until you have at least 3 distinct sources, each "
                                    "cited, then call finish."
                                )
                            )
                        ],
                    )
                )
                continue

            response_parts: list[types.Part] = []
            finished_this_turn = False
            for call in function_calls:
                name = call.name or ""
                args = dict(call.args or {})
                trace.log_event("function_call", {"name": name, "args": args})
                result = _run_tool(name, args, state)
                trace.log_event("function_result", {"name": name, "result": result})
                response_parts.append(
                    types.Part.from_function_response(name=name, response=result)
                )
                if name == "finish":
                    finished_this_turn = True

            contents.append(types.Content(role="user", parts=response_parts))
            state.steps += 1
            model_finished = finished_this_turn
    finally:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        trace.save_trace(str(Path("traces") / f"run_{timestamp}.jsonl"))

    return state
