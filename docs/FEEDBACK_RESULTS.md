# Timing-feedback phase-aware scheduler

Implemented and validated October 25, 2026, using the existing offline local
model and environment. No installation or weights download was needed.

## Objective and implementation

User objective: reasonably smooth generated output while keeping first-token
waiting low. Implemented a **soft output-gap target** controller, rather than
claiming that decoder count alone is enough to balance both.

Before prefill, calculate:

```text
headroom = target gap - oldest ready decoder's token age
           - 1.2 * ready decoder count * estimated decode-step time
```

Select the largest of 32/64/128/256/512 prompt tokens whose estimated prefill
cost, multiplied by 1.2, fits that headroom. Update time estimates from completed
work with EWMA alpha .25; initialize prefill cost at .0035 seconds/input-token
and decode cost at .05 seconds/step. All estimates reset at the start of a run.
No future execution time or output length is supplied to the controller.

With no decoder ready, use 128-token chunks to avoid a long initial prefill
turn delaying discovery of short requests. If no chunk fits, allow 32 anyway
and log infeasibility: waiting prefills must still make progress. After a
prefill turn, every ready decoder gets one step, including any newly finished
prefill. Rotate eligible requests, preserve separate KV caches.

The target is **not guaranteed**: cost estimates can be wrong, the minimum
chunk can exceed available headroom, and a newly completed prefill can add a
decoder beyond the pre-turn reserve. The cost model is deliberately simple,
ignoring detailed context-length-dependent costs. The recorded predicted bound
is only a prediction for existing decoders, not a real-time guarantee.

## Experiment

Fresh fixed128 and count-adaptive controls versus feedback targets .5 and
1 second. Five prompts (860/17/370/18/221 tokens), all arriving at zero, 32-token
output cap, three trials per setting: 12 runs/60 responses. Seeded shuffled case
order, identical warm-up/cache reset, greedy output, independent request caches.
Shared synchronized unbatched model; recorded default device `Device(gpu, 0)`.
This does not place requests on separate CPUs or add cross-request batching.

Targets were selected as experimental trade-off settings, not validated
human-perception thresholds. Fixed128 and both feedback variants have the same
128-token startup budget; count-adaptive starts at 512, so comparisons against
that policy also include a cold-start difference, not an EWMA-only ablation.

## Results

Means across three trials, first averaging request metrics within each run.

| Policy | TTFT (s) | Completion latency (s) | TPOT (ms/token) | Mean per-request maximum gap (s) | Makespan (s) | Output tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 128 | 3.234 | 10.869 | 246.3 | 0.543 | 11.410 | 14.023 |
| Count adaptive | 3.998 | 11.076 | 228.3 | 0.679 | 11.408 | 14.027 |
| Feedback, 0.5 s target | 4.171 | 10.304 | 197.8 | 0.315 | 11.812 | 13.545 |
| Feedback, 1.0 s target | 3.233 | 10.843 | 245.5 | 0.541 | 11.375 | 14.066 |

| Policy | Gaps over 0.5 s | Gaps over 1 s | Mean empirical within-run gap p95 (s) | Largest gap across all trials (s) |
| --- | ---: | ---: | ---: | ---: |
| Fixed 128 | 17.42% | 0% | 0.594 | 0.646 |
| Count adaptive | 10.97% | 0% | 0.594 | 0.986 |
| Feedback, 0.5 s | 0% | 0% | 0.301 | 0.383 |
| Feedback, 1.0 s | 16.99% | 0% | 0.588 | 0.645 |

Each setting contributed 465 measured inter-token intervals (155 per run).
First-token delay is measured separately and is not an inter-token interval.
The p95 is an empirical descriptive statistic over correlated intervals, not
a production latency guarantee. All three .5-second runs had zero violations.

The stricter controller produced smoother output, but average first-token
waiting increased by about .94 s versus fixed128 and workload throughput fell.
The mean worst-of-five TTFT increased from 6.752 to 9.541 s. The largest observed
TTFT was 9.574 s under the stricter policy versus 6.800 s for fixed128, showing
that a waiting long prompt can lose even when average completion improves.
The looser target selected exactly the same chunk pattern as fixed128, so its
small timing differences should be treated as variability, not a policy win.

Raw JSON retains each trial, means, medians and sample SDs. No trial excluded.
Three repeats on a finite batch cannot establish statistical superiority or
optimal parameters. This is a measured balance knob, not a universal winner.

## Granularity and the user's switching concern

The .5-second controller used 35 prefill calls (budgets 32/64/128), 155 decode
calls and 67 phase changes per run. Fixed128 and the 1-second controller each
used 14 prefill calls, 155 decode calls and 25 phase changes. Count-adaptive
used nine prefill calls and 15 phase changes.

More frequent alternation reduced observed gaps, with a modest makespan cost
and greater waiting for the longest prompt. These measurements do not isolate
GPU context-switch overhead: model calls remain sequential, work-unit timings
include dispatch/synchronization, and no GPU profiler was used. KV caches avoid
repeating already completed prefill when switching requests.

## Validation and artifacts

- Six CPU-only fake-model tests passed, including original/new output
  equivalence, early EOS/pending-round cleanup, tiny output caps, feedback
  shrinkage under slowdown/more decoders, and infeasible-headroom fallback.
- Short real-model checks against FCFS passed for all settings.
- Independent replay passed all 12 measured traces: historical EWMA updates,
  headroom/budget calculations, phase/request order, decoder queues, work
  conservation, output equality, timing/gap metrics and 60 CSV rows.
- All responses reached 32 tokens; each request's generated IDs matched across
  every setting and trial.
- Controller: `scripts/feedback_budget.py`; shared executor:
  `scripts/fcfs_round_robin.py`; runner: `scripts/feedback_comparison.py`.
- Protocol: `experiments/007_feedback_budget.md`.
- Raw JSON, traces, per-token timestamps and CSV:
  `results/feedback-20261025T165106Z/` (Git-ignored).

```sh
.venv/bin/python scripts/test_scheduler_control.py
.venv/bin/python scripts/validate_feedback_results.py results/feedback-20261025T165106Z/measurements.json
```

This does not prove minimum achievable first-token delay under the target,
behavior for later arrivals, starvation bounds, hardware overlap, or improvement
over stock continuous batching. Later arrivals remain deferred at user request.
