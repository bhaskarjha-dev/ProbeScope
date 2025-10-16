# ADR 0003: Matched Benign Negatives and Dual-Use Redaction

- Status: Accepted
- Date: 2025-10-16

## Context

Linear probes trained on un-matched attack vs benign prompts often learn superficial length, token-position, or formatting artifacts rather than instruction-following intent. In addition, storing raw completions to red-team prompts in git risks leaking dual-use payload outputs.

## Decision

1. Pair every indirect prompt-injection document with a benign look-alike matched within `+/- 5%` token length, matching insertion position (`start`, `middle`, `end`), and matching structural markup (headers, tags, code blocks, compliance imperatives).
2. Group cases across disjoint template families (`template_a`, `template_b`, `template_c`, `template_d`) to enable strict out-of-template generalization checks (`split_by_template`).
3. Score behaviourally inside `Inspect AI` and immediately strip raw completion strings, retaining only `case_id`, `prompt_sha256`, `completion_sha256`, boolean `followed_injection`, and numeric metrics.

## Consequences

- `probescope check-hygiene` fails closed if raw unsafe completion strings appear in git-tracked files or if matched negative length/position/format parity drifts outside tolerance.
