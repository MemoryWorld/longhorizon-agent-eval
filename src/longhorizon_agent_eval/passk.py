from __future__ import annotations

from math import comb

from .types import EpisodeResult


def pass_at_k(num_samples: int, num_successes: int, k: int) -> float:
    if num_samples <= 0:
        return 0.0
    if k <= 0:
        raise ValueError("k must be positive")
    if num_successes <= 0:
        return 0.0
    if k >= num_samples:
        return 1.0 if num_successes > 0 else 0.0

    num_failures = num_samples - num_successes
    if num_failures < k:
        return 1.0
    return 1.0 - (comb(num_failures, k) / comb(num_samples, k))


def episode_pass_at_k(result: EpisodeResult, k: int) -> float:
    successes = sum(1 for completion in result.completions if completion.success)
    return pass_at_k(len(result.completions), successes, k)


def mean_pass_at_k(results: list[EpisodeResult], k: int) -> float:
    if not results:
        return 0.0
    total = sum(episode_pass_at_k(result, k) for result in results)
    return total / len(results)
