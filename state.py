"""Agent state definition and progression tracking for the research run."""

from dataclasses import dataclass, field


@dataclass
class ResearchState:
    """Mutable state collected during a single research run."""

    goal: str
    queries_run: list[str] = field(default_factory=list)
    sources: dict[str, dict] = field(default_factory=dict)
    notes: list[dict] = field(default_factory=list)
    steps: int = 0
    stop_reason: str = ""

    def add_source(self, url: str, title: str, text: str) -> None:
        """Store a source under its URL unless that URL was already recorded."""
        if url not in self.sources:
            self.sources[url] = {"title": title, "text": text}
