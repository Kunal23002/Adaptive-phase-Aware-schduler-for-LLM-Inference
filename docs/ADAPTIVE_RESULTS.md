# Adaptive prefill-budget pilot

Implemented and measured October 25, 2026. No packages or weights downloaded.

## Implementation

Before each prefill turn, count ready decoders: zero selects a 512-token budget,
one or two selects 256, three or more selects 128. Process at most that many
remaining prompt tokens for one prefill request. Then snapshot all ready
decoders, including a newly finished prefill, and give each one decode step.
Rotate prefill requests and repeat. After prefill ends, continue decoder rounds.

The sensitivity variant uses four complete decoder rounds per prefill turn.
Each round gives every snapshotted decoder one token, not four consecutive
tokens for one request. Finished requests are removed from pending turns.

These are individual sequential model calls on the shared GPU-backed executor,
not one CPU core per request, cross-request batching, or simultaneous kernels.
Model tensor operations can exploit device parallelism; the scheduler itself
does not assign hardware cores. Separate KV caches preserve progress; switching
does not reload the model or repeat completed prefill. The final prefill forward
produces the first output token. No GPU kernel is interrupted.

## Experimental controls

Five prompts, 860/17/370/18/221 tokens, all ready at zero. Three trials each of
fixed 128/256/512, adaptive one-round and adaptive four-round schedules: 15 runs,
75 responses. Same local Llama 3.2 3B Instruct 4-bit, greedy generation, independent
caches, 32-token output cap, common warm-up and cache reset, seeded shuffled
case order. Fixed controls use the same one-prefill/one-decoder-round cycle;
they are not identical to earlier request-RR or one-step phase alternation.

## Results

Means across three trial means; each trial first averages its five requests.
TPOT averages intervals after the first token, including time waiting for
other requests and prefill. No first-token latency is included in TPOT.

| Setting | TTFT (s) | Completion latency (s) | TPOT (ms/token) | Mean per-request maximum gap (s) | Makespan (s) | Output tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 128, one round | 3.658 | 12.558 | 287.1 | 0.706 | 13.164 | 12.165 |
| Fixed 256, one round | 4.459 | 15.860 | 367.8 | 2.895 | 16.271 | 11.099 |
| Fixed 512, one round | 4.290 | 13.393 | 293.6 | 1.792 | 13.666 | 11.730 |
| Adaptive, one round | 4.611 | 12.017 | 238.9 | 0.703 | 12.368 | 12.969 |
| Adaptive, four rounds | 5.051 | 10.875 | 187.9 | 0.690 | 12.050 | 13.292 |

**Important variability:** fixed-256 trial 3 took 24.997 s, versus 11.568 and
12.246 s in its first two trials. Cause was not measured; do not attribute it
to scheduling overhead, memory pressure, or thermals. Retained without exclusion.
Its mean maximum-gap statistic is also strongly affected by that trial.

For transparent sensitivity to this slow trial, medians across all three trials
(not a filtered subset) are:

| Setting | TTFT median (s) | Completion median (s) | TPOT median (ms/token) | Makespan median and range (s) |
| --- | ---: | ---: | ---: | --- |
| Fixed 128 | 3.440 | 12.663 | 285.0 | 13.304 [12.633, 13.555] |
| Fixed 256 | 3.487 | 11.868 | 270.3 | 12.246 [11.568, 24.997] |
| Fixed 512 | 4.280 | 13.295 | 302.1 | 13.539 [12.994, 14.466] |
| Adaptive, one round | 4.298 | 11.678 | 238.1 | 12.028 [11.832, 13.244] |
| Adaptive, four rounds | 4.893 | 10.807 | 190.6 | 11.994 [11.591, 12.566] |

The adaptive rule did not improve every metric: fixed 128 had the lowest mean
TTFT. Four decoder rounds improved observed mean TPOT and request completion
versus one round, but delayed first tokens, especially for waiting prompts.
This matches the user's concern that giving only one token opportunity between
prefill turns may be insufficient for smooth output. It is evidence about
allocation/granularity, not proof of a hardware context-switch penalty.

## Alternation and overhead

| Setting | Prefill calls | Decode calls | Phase changes | Mean host residual (ms) |
| --- | ---: | ---: | ---: | ---: |
| Fixed 128 | 14 | 155 | 25 | 17.2 |
| Fixed 256 | 9 | 155 | 15 | 24.5 |
| Fixed 512 | 6 | 155 | 9 | 9.6 |
| Adaptive, one round | 9 | 155 | 15 | 13.8 |
| Adaptive, four rounds | 9 | 155 | 15 | 7.3 |

The adaptive budget sequence was 512,512,256,256,256,128,128,128,128 in every
trial of both variants, exercising all three count-based branches. Four rounds
increased decode opportunities between prefills but did NOT reduce the total
phase-change count in this finite workload. It redistributed the same 155 decode
calls, which is why average request completion can fall with similar makespan.

Host residual is makespan minus summed synchronized work-unit durations. It is
small here but is NOT total scheduling/switching overhead: work-unit durations
include host model dispatch, GPU execution and synchronization. Without a GPU
profiler or controlled overhead experiment we cannot separate those costs.

## Validation and reproducibility

- Four CPU-only fake-model tests passed: original/new policy output equivalence,
  all adaptive budget branches, early EOS with queued rounds, one-token output,
  and rejection of zero rounds. These are control-flow tests, not GPU evidence.
- Short real-model checks against FCFS passed for all five settings.
- Independent trace replay passed all 15 measured runs: phase/request selection,
  decoder snapshots/rounds, budgets, completion removal, input-work conservation,
  timing identities, and 75 CSV rows. Each response reached 32 output tokens;
  generated token IDs matched per request across every setting and trial.
- Protocol: `experiments/006_adaptive_budget.md`; runner:
  `scripts/adaptive_comparison.py`; validator: `scripts/validate_adaptive_results.py`.
- Raw per-token timings/traces, means/sample SDs and CSV:
  `results/adaptive-20261025T073640Z/` (Git-ignored).

```sh
.venv/bin/python scripts/test_scheduler_control.py
.venv/bin/python scripts/validate_adaptive_results.py results/adaptive-20261025T073640Z/measurements.json
```

Three repetitions, a slow unexplained trial, all-at-zero arrivals and short
equal outputs limit conclusions. This is an implemented heuristic with measured
trade-offs, not optimal thresholds, established statistical superiority,
starvation resistance, or improvement over stock continuous batching.
