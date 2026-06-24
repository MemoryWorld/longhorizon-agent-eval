from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class CompletionSample:
    attempt_id: str
    success: bool
    output_tokens: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EpisodeResult:
    sample_id: str
    split: str
    trajectory_tokens: int
    completions: list[CompletionSample]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
