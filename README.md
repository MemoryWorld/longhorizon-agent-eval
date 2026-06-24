# Long-Horizon Agent Eval

Split-aware evaluation utilities for long-horizon agent training.

The initial scaffold focuses on three problems that are easy to get wrong in RL evaluation:

- computing `pass^k` consistently across repeated attempts
- separating `covered`, `uncovered`, and `unseen` samples
- checking that assistant targets align with rendered chat prompts

## Quick start

```bash
cd /home/torch/longhorizon-agent-eval
PYTHONPATH=src python -m longhorizon_agent_eval.cli --input examples/sample_results.jsonl --k 1 --k 4
PYTHONPATH=src python -m longhorizon_agent_eval.cli --input /home/torch/agentic-grpo-longhorizon/output_demo --k 1 --k 4
```

## Layout

```text
configs/
docs/
src/longhorizon_agent_eval/
tests/
```
