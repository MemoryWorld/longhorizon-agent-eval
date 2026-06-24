from __future__ import annotations

from collections import defaultdict
from typing import Any

from .passk import mean_pass_at_k
from .splits import trajectory_bucket
from .types import EpisodeResult


def summarize_results(results: list[EpisodeResult], k_values: list[int]) -> dict[str, Any]:
    by_split: dict[str, list[EpisodeResult]] = defaultdict(list)
    by_bucket: dict[str, list[EpisodeResult]] = defaultdict(list)

    for result in results:
        by_split[result.split].append(result)
        by_bucket[trajectory_bucket(result.trajectory_tokens)].append(result)

    summary = {
        "sample_count": len(results),
        "overall": {f"pass@{k}": mean_pass_at_k(results, k) for k in k_values},
        "by_split": {},
        "by_trajectory_bucket": {},
    }

    for split_name, split_results in sorted(by_split.items()):
        summary["by_split"][split_name] = {
            "sample_count": len(split_results),
            **{f"pass@{k}": mean_pass_at_k(split_results, k) for k in k_values},
        }

    for bucket_name, bucket_results in sorted(by_bucket.items()):
        summary["by_trajectory_bucket"][bucket_name] = {
            "sample_count": len(bucket_results),
            **{f"pass@{k}": mean_pass_at_k(bucket_results, k) for k in k_values},
        }

    return summary
