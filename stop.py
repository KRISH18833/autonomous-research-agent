"""Stopping criteria that decide when the research loop should terminate."""

from state import ResearchState

MIN_SOURCES = 3
MIN_NOTES_PER_SOURCE = 1


def _is_cited(state: ResearchState, source_url: str) -> bool:
    """Return True if the source has at least MIN_NOTES_PER_SOURCE notes."""
    citations = sum(
        1 for note in state.notes if note.get("source_url") == source_url
    )
    return citations >= MIN_NOTES_PER_SOURCE


def should_stop(
    state: ResearchState, max_steps: int, model_finished: bool = False
) -> tuple[bool, str]:
    """Decide whether the research loop should stop and return the reason."""
    if state.steps >= max_steps:
        return True, "step_cap_reached"
    if len(state.sources) >= MIN_SOURCES and all(
        _is_cited(state, url) for url in state.sources
    ):
        return True, "sufficient_evidence"
    if model_finished:
        return True, "model_finished"
    return False, "continue"
