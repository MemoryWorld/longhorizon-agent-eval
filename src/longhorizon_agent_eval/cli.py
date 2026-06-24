from __future__ import annotations

import argparse
import json
from pathlib import Path

from .report import summarize_results
from .splits import SplitManifest
from .types import CompletionSample, EpisodeResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Long-horizon agent evaluation")
    parser.add_argument("--input", required=True, help="JSONL file of episode results")
    parser.add_argument("--manifest", help="Optional manifest file; defaults to <input>/manifest.json")
    parser.add_argument("--k", type=int, action="append", default=[1, 4], help="pass@k values")
    return parser.parse_args()


def resolve_paths(input_path: str | Path, manifest_path: str | Path | None) -> tuple[Path, Path | None]:
    input_ref = Path(input_path)
    if input_ref.is_dir():
        results_path = input_ref / "results.jsonl"
        resolved_manifest = Path(manifest_path) if manifest_path else input_ref / "manifest.json"
        return results_path, resolved_manifest
    resolved_manifest = Path(manifest_path) if manifest_path else None
    return input_ref, resolved_manifest


def load_results(
    path: str | Path,
    manifest_path: str | Path | None = None,
) -> list[EpisodeResult]:
    results_path, resolved_manifest = resolve_paths(path, manifest_path)
    manifest = None
    if resolved_manifest is not None and resolved_manifest.exists():
        manifest = SplitManifest.from_path(resolved_manifest)

    results: list[EpisodeResult] = []
    with results_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            declared_split = payload.get("split")
            if manifest is not None:
                manifest_split = manifest.label_for(payload["sample_id"])
                if declared_split is not None and declared_split != manifest_split:
                    raise ValueError(
                        f"Split mismatch for {payload['sample_id']}: "
                        f"{declared_split} != {manifest_split}"
                    )
                split = manifest_split
            else:
                split = declared_split
            if split is None:
                raise ValueError(f"Missing split for sample {payload['sample_id']}")
            completions = [CompletionSample(**item) for item in payload["completions"]]
            results.append(
                EpisodeResult(
                    sample_id=payload["sample_id"],
                    split=split,
                    trajectory_tokens=int(payload["trajectory_tokens"]),
                    completions=completions,
                    metadata=payload.get("metadata", {}),
                )
            )
    return results


def main() -> None:
    args = parse_args()
    results = load_results(args.input, args.manifest)
    summary = summarize_results(results, args.k)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
