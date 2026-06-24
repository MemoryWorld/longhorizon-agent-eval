from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

VALID_SPLITS = {"covered", "uncovered", "unseen"}


def normalize_split(value: str) -> str:
    normalized = value.strip().lower()
    if normalized not in VALID_SPLITS:
        raise ValueError(f"Invalid split: {value}")
    return normalized


def trajectory_bucket(tokens: int) -> str:
    if tokens <= 2048:
        return "0-2k"
    if tokens <= 8192:
        return "2k-8k"
    if tokens <= 16384:
        return "8k-16k"
    return "16k+"


@dataclass(slots=True)
class SplitManifest:
    covered_ids: set[str] = field(default_factory=set)
    unseen_ids: set[str] = field(default_factory=set)

    def label_for(self, sample_id: str) -> str:
        if sample_id in self.unseen_ids:
            return "unseen"
        if sample_id in self.covered_ids:
            return "covered"
        return "uncovered"

    @classmethod
    def from_path(cls, path: str | Path) -> "SplitManifest":
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls(
            covered_ids=set(payload.get("covered_ids", [])),
            unseen_ids=set(payload.get("unseen_ids", [])),
        )
