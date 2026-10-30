# Native continuous batching versus custom schedulers

## Why this comparison supplements earlier work

Earlier experiments isolated scheduler choices on a common custom executor.
This experiment compares that executor with the actual installed native MLX-LM
continuous-batching engine. A native advantage would not invalidate the earlier
findings: the questions are policy trade-offs versus whole-engine behavior.
The objective is comparison, not a claim of beating native MLX.

## Matched workload and measurement

Existing Llama 3.2 3B Instruct 4-bit checkpoint/revision, same GPU, greedy
decoding, fresh independent request caches, EOS respected, 32-token output cap.
Five identical raw prompts: 860/17/370/18/221 tokens. All five ready at zero;
no later arrivals, chat template, prefix reuse or HTTP. Model load,
tokenization and initial cache/queue construction excluded from both timers.

Native uses MLX-LM 0.32.2 `BatchGenerator.insert` and `next`, with installed
batch-limit defaults (prefill 8, decode 32). Test default prefill size 2048 and
a 128-token variant. Custom policies are rerun freshly in the same session:
FCFS, RR, SJF, HRRN, prefill/decode priority, balanced phase alternation,
fixed128 round-based, count adaptive and .5/1-second feedback.

Three shuffled trial blocks, 13 cases each: 39 runs/195 responses. Same small
warm-up/cache reset before each run. Existing setup only; no downloads.
Small native/custom real-model output check passed before measured trials.

Native token timestamps are recorded when public `next` returns; tokens in a
batch share the return timestamp. Custom token timestamps are recorded at the
completion of each synchronized work unit. Completion means the final output
token becoming available, and makespan is the final output across all requests.
Native asynchronous lookahead/cleanup drain is outside response timing and
recorded separately; every drain finishes before starting another case.

## Interpretation limits

Matching inputs and observation definitions does not make execution identical.
Native combines requests into batches, may pad prompts, computes logprob data,
uses asynchronous lookahead, and exposes tokens at a coarser response boundary.
Custom policies use synchronized unbatched model calls. Therefore observed
differences cannot be attributed only to scheduling policy or batching alone.
The native default/chunk128 comparison is a within-native comparison; the custom
policy comparisons are within-custom; native-versus-custom is whole-executor.

This batch exercises the native continuous-batching engine with concurrent
requests, but does not establish its behavior under continuing arrivals. Three
trials do not establish significance, production tail latency, or GPU overlap.
All timing outliers must be retained and described, not silently excluded.

## Reproduction and validation

Protocol: `experiments/008_native_comparison.md`; runner:
`scripts/native_comparison.py`; validator:
`scripts/validate_native_comparison.py`. CPU-only tests are
`scripts/test_native_comparison.py` (wrapper/formulas) and
`scripts/test_scheduler_control.py` (scheduler behavior/availability timing).

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/native_comparison.py
```

Completed and independently validated October 25, 2026. Seven scheduler
control-flow tests and two native-wrapper/metric tests passed. All 39 runs
completed; all 195 responses reached 32 tokens. Each request's token IDs matched
across every setting and trial. Independently verified availability traces,
custom prompt/decode work conservation, common metric formulas, summaries and
the 195-row CSV. Raw data:
`results/native-comparison-20261025T174041Z/` (Git-ignored).

```sh
.venv/bin/python scripts/validate_native_comparison.py results/native-comparison-20261025T174041Z/measurements.json
```

## Measured results

Means across three trials. Request metrics are first averaged across the five
requests within each trial. TPOT includes waiting after the first token;
maximum-gap column averages the five per-request largest gaps, not the single
worst interval in the entire experiment. Throughput is the average of trial
throughputs, not 160 divided by the average makespan.

| Setting | TTFT (s) | Output completion (s) | TPOT (ms/token) | Mean per-request maximum gap (s) | Makespan (s) | Output tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native, default 2048 | 15.859 | 18.858 | 96.8 | 0.128 | 18.858 | 8.522 |
| Native, 128 | 5.904 | 10.279 | 141.1 | 0.529 | 10.493 | 15.389 |
| FCFS | 7.143 | 8.444 | 42.0 | 0.049 | 12.472 | 12.946 |
| Round Robin | 3.064 | 11.488 | 271.7 | 0.995 | 11.737 | 13.642 |
| SJF | 5.227 | 6.501 | 41.1 | 0.054 | 15.750 | 11.153 |
| HRRN | 6.408 | 7.592 | 38.2 | 0.043 | 11.694 | 13.693 |
| Prefill priority | 2.906 | 11.708 | 283.9 | 3.042 | 11.786 | 13.586 |
| Decode priority | 5.236 | 6.427 | 38.4 | 0.045 | 11.778 | 13.596 |
| Balanced phases | 3.144 | 11.791 | 279.0 | 1.406 | 12.093 | 13.291 |
| Fixed128, decoder rounds | 3.376 | 11.501 | 262.1 | 0.573 | 12.101 | 13.245 |
| Count adaptive | 4.240 | 11.841 | 245.2 | 0.731 | 12.198 | 13.133 |
| Feedback .5 s | 4.317 | 10.477 | 198.7 | 0.311 | 12.118 | 13.204 |
| Feedback 1 s | 3.434 | 11.133 | 248.3 | 0.556 | 11.696 | 13.688 |

## Main comparison: native versus adaptive

Native128 completed this workload fastest on average and had the highest mean
output throughput of these settings. Compared with feedback .5 s, it also had
faster average token spacing (141.1 versus 198.7 ms). However, native128 started
responses later on average (5.904 versus 4.317 s) and had more large gaps.

| Setting | Gaps above .5 s | Mean within-run empirical gap p95 (s) | Largest gap across all trials (s) |
| --- | ---: | ---: | ---: |
| Native2048 | 0% | 0.109 | 0.179 |
| Native128 | 6.67% | 0.575 | 0.765 |
| Count adaptive | 10.97% | 0.638 | 1.107 |
| Feedback .5 s | 0% | 0.310 | 0.395 |
| Feedback 1 s | 16.77% | 0.614 | 0.658 |

Each setting contributes 465 inter-token intervals. The p95 is a descriptive
within-run statistic over correlated intervals, averaged across trials; not a
production tail guarantee. First-token waiting is not included in those gaps.
Feedback .5 s had no target violations in these trials, not a general guarantee.
It also had worse mean worst-of-five TTFT than native128 (9.746 versus 7.630 s),
so its lower average TTFT does not mean every request starts sooner.

Native2048 had long initial waiting followed by fast, steady batched decoding.
Native128 substantially reduced initial waiting and total completion time, but
introduced prefill interference into visible output. The native source right-pads
each prompt batch to its longest member: for default2048 the first batch has
five rows of 859 positions, although only 1,481 real prefix tokens precede the
five final prompt tokens. Padding is a source-supported plausible contributor,
not a measured causal attribution; kernel shape, cache operations, asynchronous
execution and response boundaries also differ. The default setting is not
necessarily an optimal native configuration for this mixed-length workload.

The result is not a universal winner: native128 favors total throughput and
average token speed; strict feedback trades some throughput for earlier average
starts and fewer long output interruptions. Traditional policies remain useful
reference points showing how latency is distributed among requests.

## Variability retained

| Setting | TTFT mean +/- sample SD (s) | Makespan median (s) | Makespan range (s) |
| --- | --- | ---: | --- |
| Native2048 | 15.859 +/- 1.293 | 17.960 | 17.934–20.681 |
| Native128 | 5.904 +/- 0.703 | 9.774 | 9.741–11.964 |
| SJF | 5.227 +/- 1.310 | 12.066 | 12.046–23.137 |
| Feedback .5 s | 4.317 +/- 0.089 | 12.145 | 11.963–12.247 |

SJF trial 1 took 23.137 s; its slowest recorded unit was R1 prefill at 5.462 s.
Cause unknown; do not attribute this to SJF or memory/thermal pressure. It is
included in all means. Several third-block cases were slower too. No background
load, power, temperature or memory-pressure measurements establish the cause.
Native cleanup/drain ranged .027–.056 s, excluded from output-completion timing.
Raw JSON preserves all trial values, medians and sample SDs, with no exclusions.

Earlier HTTP and isolated-executor results remain separate evidence. Do not pool
their numbers into this fresh availability-timed comparison. The previous
policy experiments establish controlled trade-offs; this experiment establishes
how the implementations compare on one matched workload.
