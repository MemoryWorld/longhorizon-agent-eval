import unittest

from longhorizon_agent_eval.alignment import render_twice_diff


class AlignmentTest(unittest.TestCase):
    def test_stable_render_passes(self) -> None:
        messages = [{"role": "assistant", "content": "Final answer"}]

        def render_fn(items: list[dict[str, str]]) -> str:
            return "assistant: " + items[-1]["content"]

        result = render_twice_diff(render_fn, messages, "Final answer")
        self.assertTrue(result.spans_match)

    def test_unstable_render_fails(self) -> None:
        messages = [{"role": "assistant", "content": "Final answer"}]
        rendered = iter(["assistant: Final answer", "assistant:\nFinal answer"])

        def render_fn(_: list[dict[str, str]]) -> str:
            return next(rendered)

        result = render_twice_diff(render_fn, messages, "Final answer")
        self.assertFalse(result.spans_match)
