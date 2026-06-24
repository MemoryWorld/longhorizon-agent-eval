import unittest

from longhorizon_agent_eval.passk import episode_pass_at_k, pass_at_k
from longhorizon_agent_eval.types import CompletionSample, EpisodeResult


class PassKTest(unittest.TestCase):
    def test_combinatorial_pass_at_k(self) -> None:
        self.assertAlmostEqual(pass_at_k(num_samples=4, num_successes=1, k=1), 0.25)
        self.assertAlmostEqual(pass_at_k(num_samples=4, num_successes=1, k=2), 0.5)
        self.assertAlmostEqual(pass_at_k(num_samples=4, num_successes=1, k=4), 1.0)

    def test_episode_pass_at_k(self) -> None:
        result = EpisodeResult(
            sample_id="sample-1",
            split="unseen",
            trajectory_tokens=9000,
            completions=[
                CompletionSample(attempt_id="a", success=False, output_tokens=120),
                CompletionSample(attempt_id="b", success=True, output_tokens=140),
                CompletionSample(attempt_id="c", success=False, output_tokens=160),
                CompletionSample(attempt_id="d", success=False, output_tokens=180),
            ],
        )
        self.assertAlmostEqual(episode_pass_at_k(result, 1), 0.25)
        self.assertAlmostEqual(episode_pass_at_k(result, 2), 0.5)
