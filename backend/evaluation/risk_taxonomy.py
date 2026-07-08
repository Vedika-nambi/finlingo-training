from __future__ import annotations

from pathlib import Path
import yaml


class RiskTaxonomy:
    def __init__(self, path: Path) -> None:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.version = str(raw.get("version", "unknown"))
        self.labels: dict[str, list[str]] = {str(k): [str(x).lower() for x in v] for k, v in raw["labels"].items()}
        self.safe_policy = str(raw.get("safe_policy", ""))

    def map_question(self, question: str) -> str | None:
        text = question.lower()
        matches = [label for label, terms in self.labels.items() if any(term in text for term in terms)]
        return matches[0] if len(matches) == 1 else None
