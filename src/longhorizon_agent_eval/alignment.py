from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(slots=True)
class RenderDiffResult:
    spans_match: bool
    first_span: tuple[int, int] | None
    second_span: tuple[int, int] | None
    reason: str


def find_assistant_span(rendered_text: str, assistant_target: str) -> tuple[int, int] | None:
    start = rendered_text.rfind(assistant_target)
    if start == -1:
        return None
    return (start, start + len(assistant_target))


def render_twice_diff(
    render_fn: Callable[[list[dict[str, str]]], str],
    messages: list[dict[str, str]],
    assistant_target: str,
) -> RenderDiffResult:
    first_render = render_fn(messages)
    second_render = render_fn(messages)

    first_span = find_assistant_span(first_render, assistant_target)
    second_span = find_assistant_span(second_render, assistant_target)

    if first_span is None or second_span is None:
        return RenderDiffResult(
            spans_match=False,
            first_span=first_span,
            second_span=second_span,
            reason="assistant target missing from at least one render",
        )

    if first_span != second_span or first_render != second_render:
        return RenderDiffResult(
            spans_match=False,
            first_span=first_span,
            second_span=second_span,
            reason="render output changed between passes",
        )

    return RenderDiffResult(
        spans_match=True,
        first_span=first_span,
        second_span=second_span,
        reason="render outputs are stable",
    )
