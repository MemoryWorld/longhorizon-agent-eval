# Long-Horizon Agent Eval Plan

## Summary

Build an evaluation framework that can score long-horizon agent runs independently from the training stack. The first milestone is a reliable `pass^k` implementation, split-aware aggregation, and a basic alignment check for rendered assistant targets.

## Phase 1

- define episode result and completion data models
- implement `pass^k` at the episode and aggregate levels
- add split labeling and trajectory-length bucketing
- add a render-twice diff helper for target alignment checks

## Phase 2

- accept real rollout logs from the training repo
- emit machine-readable reports for covered, uncovered, and unseen tasks
- add richer alignment diagnostics with tokenizer-aware masks

## Test cases

- `pass^k` matches the combinatorial formula
- split labels and trajectory buckets are deterministic
- stable render functions pass alignment checks and unstable ones fail

## Defaults

- default `k` values are 1 and 4
- unseen takes precedence over covered when both manifests contain a sample
- long-horizon buckets start at 8k tokens
