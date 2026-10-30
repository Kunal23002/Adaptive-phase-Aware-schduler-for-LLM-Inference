# Explicit phase-aware policy pilot

Completed and validated October 25, 2026. Raw run timestamps are UTC.

## Setup

Five prompts (860/17/370/18/221 tokens), all ready at zero; three trials per
policy, 12 runs and 60 responses. Llama 3.2 3B Instruct 4-bit on the existing
Apple M1 setup; 128-token prefill chunks and 32 generated tokens per request.
Independent KV caches, shared model, greedy decoding, synchronized work units.
Policy order was shuffled within each trial block with seed 259; each run had
the same small warm-up. No installation or model download was needed.

This is the common **unbatched direct-call executor**, not the stock batched
HTTP server. Compare the fresh Round Robin reference below, not earlier HTTP
timings. Protocol: `experiments/005_phase_policies.md`.

## What changed

- Round Robin: rotate requests after one prefill chunk or one decode step.
- Prefill priority: serve prefill whenever any prefill is ready.
- Decode priority: serve decode whenever any decode is ready.
- Balanced phases: alternate one prefill chunk and one decode step if both
  are ready; otherwise serve the available phase. Starts with prefill.

Phase policies rotate among requests eligible for the selected phase. A final
prefill produces the first token immediately; later tokens require decode.
Balanced means equal opportunities in work units, not equal elapsed time.
These are cooperative scheduling boundaries, not interruption of GPU kernels.

## Measured results

Means across three trials. Request-level metrics are first averaged across
the five requests within a trial. See `docs/METRICS.md` for formulas.

| Policy | TTFT (s) | Completion latency (s) | TPOT (ms/token) | Mean per-request maximum gap (s) | Makespan (s) | Output tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Round Robin | 3.070 | 11.783 | 281.1 | 1.017 | 12.033 | 13.314 |
| Prefill priority | 2.863 | 11.846 | 289.8 | 2.983 | 11.925 | 13.434 |
| Decode priority | 5.192 | 6.420 | 39.6 | 0.046 | 11.736 | 13.642 |
| Balanced phases | 3.062 | 11.850 | 283.5 | 1.414 | 12.191 | 13.124 |

Prefill priority has the lowest mean first-token delay in this pilot, but a
short prompt can emit its first token then wait while other prompts prefill.
That explains its much larger maximum gaps despite a similar average TPOT.

Decode priority protects output smoothness and has lower average completion
latency here, at the cost of delaying first tokens for waiting prompts. The
mean worst-of-five TTFT is 10.471 s, versus 6.480 s for RR, 5.709 s for prefill
priority and 6.191 s for balanced phases. This is not a population p95.

Balanced alternation did not show a clear advantage over RR in this workload.
Throughput differences are modest; three trials do not establish statistical
superiority. The result is a latency allocation trade-off, not a universal winner.

## Validation and evidence

- Short-prompt output checks against FCFS passed for all four policies.
- Independently replayed all 12 measured queues from prompt sizes and output
  counts; verified phase choices, within-phase order, and readiness snapshots.
- Each run had 14 prefill units plus 155 decode units (169 total).
- All 60 responses reached 32 tokens; each request's generated IDs matched
  across all policies and trials. Timing formulas and the 60-row CSV passed.
- Runner: `scripts/phase_policy_comparison.py`; independent validator:
  `scripts/validate_phase_results.py`.
- Raw JSON, per-trial values/sample SDs and per-request CSV:
  `results/phase-policies-20261025T033609Z/` (Git-ignored).

Validation command:

```sh
.venv/bin/python scripts/validate_phase_results.py results/phase-policies-20261025T033609Z/measurements.json
```

## Scope and next question

This demonstrates actual phase-dependent selection and preserved outputs.
It does not demonstrate GPU overlap, a better stock continuous-batching
engine, adaptive budgets, starvation resistance, or behavior under sustained
arrivals. All requests arrive together and output lengths are equal and short.

Suggested next experiment: keep these policies fixed and introduce staggered
arrivals and mixed prompt/output lengths. Check whether their latency trade-offs
persist before designing an adaptive policy.
