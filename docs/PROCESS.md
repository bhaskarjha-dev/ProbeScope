# Engineering Process

ProbeScope follows a spec-driven, test-first engineering process enforced by repository gates rather than external workflow tools.

## 1. Pre-Registration and Architectural Decisions

- Experimental claims and deviation tolerances for `arXiv:2406.00799` are locked in `manifests/repro_taskdrift.yaml` and `docs/repro-protocol.md` prior to running downstream probe sweeps.
- Key technical decisions and environment boundaries are recorded under `docs/adr/`:
  - `0001-reprolog-taskdrift-protocol.md` (pre-registered ancestry enforcement)
  - `0002-circuit-tracer-env-isolation.md` (isolating `circuit-tracer` `nnsight` backend from `TransformerLens 4`)
  - `0003-matched-negative-pairing-and-redaction.md` (`+/- 5%` token parity and SHA-256 completion redaction)
  - `0004-gemma-scope-2-pure-pytorch.md` (loading published JumpReLU weights directly without SAE training)

## 2. Verification Gates

Every change passes `scripts/task.ps1 check` (or `make check` on Linux CI):

1. Static formatting and linting via `ruff check` and `ruff format --check`.
2. Strict static type checking via `pyrefly check`.
3. GitHub Actions workflow security linting via `zizmor .github` and secret scanning via `gitleaks`.
4. Repository hygiene audit (`probescope check-hygiene`) checking `.gitignore`/`.git/info/exclude`, dataset SHA-256 checksums, Draft 2020-12 JSON Schemas, dual-use completion redaction, `<= 200 KB` fixture caps, and pre-registration git ancestry.
5. Unit, property (`Hypothesis`), and offline end-to-end fixture tests via `pytest`.

## 3. Manual Review Checkpoints and Failure Analysis

- Every metric in `results/*/results.json` and `evidence.json` reports sample size `n`, random seeds, numerics mode (`fp32` or `bf16`), and 95% confidence intervals (Wilson or stratified/paired bootstrap).
- Offline synthetic fixtures carry `level: "v0"`; only verified GPU and API runs promote evidence rows to `V1`.
- Negative or incomplete findings (template generalization drops, transcoder error-node shares, discrete cloud-guard thresholding limits) remain intact inside `docs/report.md` under `## What could not be explained`.
