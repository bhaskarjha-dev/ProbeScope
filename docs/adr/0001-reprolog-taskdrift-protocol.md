# ADR 0001: Pre-Registered Task-Drift Reproduction Protocol

- Status: Accepted
- Date: 2025-09-29

## Context

Activation-monitoring claims risk post-hoc threshold tuning and optimistic baseline comparisons unless replicated on published data first.

## Decision

Implement and execute the `arXiv:2406.00799` activation-delta task-drift detector (`Phi-3-mini-4k-instruct`, layers `[0, 7, 15, 23, 31]`) under a committed pre-registration manifest (`manifests/repro_taskdrift.yaml`) before running downstream `Gemma 3` probing experiments.

## Consequences

- `probescope check-hygiene` verifies git ancestry so `manifests/repro_taskdrift.yaml` strictly precedes probe result commits.
- Any difference from the paper setup (sample count, dtype, passage reconstruction) is tracked explicitly with measured delta intervals.
