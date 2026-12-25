"""Cited research report building, claim verification, and rendering."""

import json
import re
from datetime import datetime
from pathlib import Path

from state import ResearchState

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "that",
        "with",
        "from",
        "this",
        "which",
        "their",
        "into",
        "have",
        "been",
        "were",
        "also",
    }
)


def _content_words(text: str) -> set[str]:
    """Lowercase words of length >= 4 that are not stopwords."""
    return {
        word
        for word in re.findall(r"[a-z]+", text.lower())
        if len(word) >= 4 and word not in _STOPWORDS
    }


def _normalize(text: str) -> str:
    """Lowercase text and collapse runs of whitespace into single spaces."""
    return " ".join(text.lower().split())


def build_report(state: ResearchState) -> dict:
    """Build the structured report from the research state."""
    claims = []
    for claim_id, note in enumerate(state.notes, start=1):
        source_url = note.get("source_url", "")
        source = state.sources.get(source_url, {})
        claims.append(
            {
                "id": claim_id,
                "claim": note.get("claim", ""),
                "source_url": source_url,
                "source_title": source.get("title", ""),
                "evidence": note.get("evidence", ""),
            }
        )
    return {
        "goal": state.goal,
        "claims": claims,
        "sources": [
            {"url": url, "title": details.get("title", "")}
            for url, details in state.sources.items()
        ],
        "stop_reason": state.stop_reason,
    }


def verify_claims(state: ResearchState, min_overlap: float = 0.6) -> list[dict]:
    """Check each note against the text of its cited source.

    When a note carries an evidence string, overlap is the fraction of the
    evidence's content words that also appear in the source text, and coverage
    is the fraction of the claim's content words that appear in the evidence.
    Otherwise the same fraction is computed from the claim. A claim is
    supported when its overlap is at least min_overlap and covered when its
    coverage is at least 0.5.
    """
    verification = []
    for claim_id, note in enumerate(state.notes, start=1):
        claim = note.get("claim", "")
        source_url = note.get("source_url", "")
        source = state.sources.get(source_url)
        source_found = source is not None
        source_text = source.get("text", "") if source_found else ""
        source_words = _content_words(source_text)
        claim_words = _content_words(claim)

        evidence = note.get("evidence")
        coverage = 0.0
        if isinstance(evidence, str):
            method = "evidence"
            evidence_words = _content_words(evidence)
            if evidence_words:
                overlap = len(evidence_words & source_words) / len(evidence_words)
            else:
                overlap = 0.0
            if claim_words:
                coverage = len(claim_words & evidence_words) / len(claim_words)
            normalized_evidence = _normalize(evidence)
            evidence_found = bool(normalized_evidence) and (
                normalized_evidence in _normalize(source_text)
            )
        else:
            method = "claim"
            if claim_words:
                overlap = len(claim_words & source_words) / len(claim_words)
            else:
                overlap = 0.0
            evidence_found = False

        verification.append(
            {
                "id": claim_id,
                "claim": claim,
                "source_url": source_url,
                "overlap": overlap,
                "supported": overlap >= min_overlap,
                "source_found": source_found,
                "method": method,
                "evidence_found": evidence_found,
                "coverage": coverage,
                "covered": coverage >= 0.5,
            }
        )
    return verification


def render_markdown(report: dict, verification: list[dict]) -> str:
    """Render the structured report and its verification as markdown."""
    lines = [f"# Research Report: {report['goal']}", ""]

    lines.append("## Findings")
    claims = report.get("claims", [])
    if claims:
        for claim in claims:
            lines.append(
                f"- [{claim['id']}] {claim['claim']} "
                f"(source: {claim['source_url']})"
            )
            evidence = claim.get("evidence")
            if isinstance(evidence, str) and evidence.strip():
                lines.append(f"  - Evidence: {evidence}")
    else:
        lines.append("No claims recorded.")
    lines.append("")

    lines.append("## Sources")
    sources = report.get("sources", [])
    if sources:
        for source in sources:
            lines.append(f"- {source['title']} ({source['url']})")
    else:
        lines.append("No sources recorded.")
    lines.append("")

    lines.append("## Verification")
    if verification:
        for item in verification:
            percent = f"{item['overlap']:.0%}"
            coverage = f"{item.get('coverage', 0.0):.0%}"
            method = item.get("method", "claim")
            status = "supported" if item["supported"] else "unsupported"
            covered = item.get("covered", item["supported"])
            line = (
                f"- [{item['id']}] {percent} overlap ({method}) - "
                f"{status} - coverage {coverage}"
            )
            if not item["supported"] or not covered:
                line += " - NEEDS REVIEW"
            lines.append(line)
    else:
        lines.append("No claims to verify.")
    lines.append("")

    return "\n".join(lines)


def save_report(state: ResearchState, out_dir: str = "reports") -> str:
    """Write the markdown and JSON reports to out_dir and return the md path."""
    report = build_report(state)
    verification = verify_claims(state)
    markdown = render_markdown(report, verification)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    md_path = out_path / f"report_{timestamp}.md"
    md_path.write_text(markdown, encoding="utf-8")

    json_path = out_path / f"report_{timestamp}.json"
    payload = {"report": report, "verification": verification}
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return str(md_path)


def rebuild_state_from_trace(path: str) -> ResearchState:
    """Reconstruct a ResearchState from a JSONL trace written by save_trace."""
    events: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                events.append(json.loads(line))
    if not events:
        raise ValueError(f"trace has no events: {path}")

    state = ResearchState(goal="")
    goal_seen = False
    for event in events:
        event_type = event.get("type", "")
        raw_payload = event.get("payload")
        payload = raw_payload if isinstance(raw_payload, dict) else {}

        if not goal_seen:
            goal: object = None
            if event_type == "goal" and isinstance(raw_payload, str):
                goal = raw_payload
            elif "goal" in payload:
                goal = payload["goal"]
            if isinstance(goal, str):
                state.goal = goal
                goal_seen = True

        if event_type == "function_call":
            name = payload.get("name")
            args = payload.get("args") or {}
            if name == "search":
                state.queries_run.append(str(args.get("query", "")))
            elif name == "add_note":
                note = {
                    "claim": str(args.get("claim", "")),
                    "source_url": str(args.get("source_url", "")),
                }
                if "evidence" in args:
                    note["evidence"] = str(args.get("evidence", ""))
                state.notes.append(note)
        elif event_type == "function_result":
            if payload.get("name") == "read_page":
                result = payload.get("result")
                if isinstance(result, dict) and "error" not in result:
                    state.add_source(
                        result.get("url", ""),
                        result.get("title", ""),
                        result.get("text", ""),
                    )
        elif event_type == "stop":
            state.stop_reason = payload.get("reason", "")
            state.steps = payload.get("steps", state.steps)

    return state


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Rebuild a research report from a JSONL trace file."
    )
    parser.add_argument("trace_path", help="Path to a JSONL trace file.")
    cli_args = parser.parse_args()
    cli_state = rebuild_state_from_trace(cli_args.trace_path)
    print(save_report(cli_state))
