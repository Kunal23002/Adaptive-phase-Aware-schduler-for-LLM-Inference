# CPU-thread screening experiment

## Scope

This is an isolated experiment requested after the core GPU study, not an
integration of threading into the main scheduler. Uses the existing Llama 3.2
3B Instruct 4-bit checkpoint, entirely on CPU. No model/package downloads.

Five complete short prompts, 13/8/8/8/13 tokens, all ready at zero; four generated
tokens each. Compare one versus two CPU-stream workers for 12 policy variants,
one screening pass per combination: 24 runs and 120 responses. This is not the
earlier 860/17/370/18/221-token GPU workload; do not compare those latencies as
a device speedup claim. No repeated-trial confidence or policy ranking is implied.

CPU fixed prefill chunks are 4 tokens; count adaptive uses 8/4/2 and feedback
uses 1/2/4/8. The smaller units allow this bounded workload to exercise scheduling.
Feedback priors come from a common CPU calibration; .5/1-second target values
are intentionally unchanged, and may be infeasible on CPU. All cases share
the same inputs/checkpoint/greedy sampling/output caps and fresh request caches.
Case order shuffled with seed259. Model setup, stream creation, calibration
and warm-up excluded from timing. OS assigns cores; no core pinning.

## Worker and policy definitions

Each persistent Python worker owns a separate MLX CPU stream with its own
native scheduler worker. Jobs are individual prefill chunks or decode steps,
not unbounded new threads per token and not permanently reserved CPU cores.
Both workers can execute either phase. Read-only model weights are shared;
each request has its own cache and at most one in-flight job. Caches are fully
evaluated before handoff. Dependencies prohibit a request decoding before its
own prefill is complete; different requests can execute independently.

FCFS/SJF/HRRN keep a worker assigned to a whole request until it finishes,
then admit another by the respective selection rule. These are multi-server
extensions of earlier nonpreemptive policies, not the same serial ordering.
RR/phase-priority/balanced choose ready, nonbusy work at each free worker.
Fixed/count/feedback cycles can overlap one prefill with existing decoders,
then barrier before the next cycle; adaptive4 grants four decoder rounds.
It is legitimate for a policy to leave a second worker idle due to these rules.

## Parallelism measurement

Job start/end intervals show overlapping submitted model work, but alone do
not establish simultaneous execution on multiple CPU cores. The runner maps
each native CPU-stream worker via before/after Mach thread enumeration around
an independent tiny warm-up, then samples native per-thread CPU times at .1 s.
Two mapped workers accumulating combined CPU time greater than elapsed wall
time provides evidence of multicore execution, distinct from Python interval
overlap. Aggregate ratios are calculated from the first and last samples;
per-window counters use a >1.1 threshold with both workers active. Sampling and
OS placement still limit fine-grained attribution. Internal library threads
could also consume CPU; process-wide CPU time alone is not used to attribute
parallel execution to these two stream workers.

## Setup checks

Small CPU-only prefill/decode probe succeeded; decode token matched the isolated
reference. Initial full-run setup failed before measurements due to private
lazy model state created on another stream. Full main-thread forward warm-up
materializes this state before worker use. That failed attempt is excluded,
not a measured trial. Fake-model tests exercised all 24 modes, output equality,
private-cache exclusivity and nonpreemptive worker ownership before restarting.

Protocol: `experiments/009_cpu_thread_screen.md`; runner:
`scripts/cpu_thread_experiment.py`; native CPU observer:
`scripts/cpu_thread_sampling.py`; independent validator:
`scripts/validate_cpu_threads.py`. The main GPU executor remains unchanged.

## Measured results

Completed and independently validated October 25, 2026. All 24 runs completed;
all 120 responses reached the four-token cap and matched token IDs per request
across every policy and worker count. Raw results and per-request CSV:
`results/cpu-threads-20261025T185720Z/` (Git-ignored). The earlier failed setup
folder `cpu-threads-20261025T185536Z` contains no measured runs.

Each row is a single observation, not a mean over repeated trials. First-token
waiting and TPOT average the five requests within that observation. Completion
is the final output token across all five requests. Ratios are one-worker
completion time divided by two-worker completion time.

| Policy | 1-worker completion (s) | 2-worker completion (s) | Observed ratio | 1-worker mean TTFT (s) | 2-worker mean TTFT (s) | 2-worker TPOT (s/token) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FCFS | 37.34 | 25.28 | 1.48x | 20.77 | 12.49 | 1.294 |
| Round Robin | 37.11 | 20.65 | 1.80x | 22.38 | 12.85 | 2.202 |
| SJF | 35.00 | 24.76 | 1.41x | 17.96 | 11.59 | 1.023 |
| HRRN | 35.29 | 25.50 | 1.38x | 19.18 | 12.78 | 1.270 |
| Prefill priority | 39.51 | 19.18 | 2.06x | 22.21 | 11.44 | 2.347 |
| Decode priority | 35.32 | 20.79 | 1.70x | 24.04 | 13.80 | 0.864 |
| Balanced phases | 35.56 | 21.43 | 1.66x | 22.33 | 13.18 | 2.262 |
| Fixed chunk / one round | 34.19 | 32.07 | 1.07x | 22.50 | 22.27 | 1.441 |
| Count adaptive / one round | 37.51 | 32.31 | 1.16x | 24.27 | 22.11 | 1.477 |
| Count adaptive / four rounds | 38.38 | 37.28 | 1.03x | 23.07 | 22.20 | 0.632 |
| Timing feedback .5 s | 33.72 | 31.72 | 1.06x | 24.35 | 24.00 | 0.623 |
| Timing feedback 1 s | 35.09 | 31.37 | 1.12x | 25.35 | 23.58 | 0.636 |

Two workers reduced observed completion time in every pair, but gains varied
greatly. Values near 1.03–1.12x should not be treated as established improvements
from one pass. The prefill-priority ratio of 2.06x exceeds the nominal two-worker
factor slightly; do not claim established superlinear scaling. CPU placement,
frequency, caches and uncontrolled variation were not isolated.

Prefill priority had the shortest observed completion and lowest mean TTFT
among two-worker cases, but its largest output gap was 5.749 s. Decode priority
completed in 20.79 s with a 2.084 s largest gap. Timing feedback had much shorter
largest gaps (.697/.750 s), but greater first-token waiting and weaker use of
parallel resources. These are different response trade-offs, not one winner.

## Native CPU parallelism and phase overlap

The following aggregate CPU/wall ratio counts only the two mapped native stream
workers, not the Python coordinator or all library threads. Ratios above one
mean those stream workers consumed more CPU time than could fit on one core
over the observation period. Cross-phase evidence windows additionally require
the full sampling window (with a 2 ms margin) to be inside two different-phase
jobs, both native workers accruing CPU time, and combined CPU >1.1 times wall.

| Policy, two workers available | Tracked native CPU / wall | Overlapping prefill/decode job time (s) | Cross-phase native-parallel evidence windows |
| --- | ---: | ---: | ---: |
| FCFS | 1.393 | 14.571 | 117 |
| Round Robin | 1.714 | 5.308 | 38 |
| SJF | 1.492 | 8.316 | 54 |
| HRRN | 1.407 | 14.598 | 119 |
| Prefill priority | 1.840 | 0.108 | 0 |
| Decode priority | 1.695 | 6.377 | 45 |
| Balanced phases | 1.637 | 9.856 | 78 |
| Fixed chunk / one round | 1.123 | 9.342 | 76 |
| Count adaptive / one round | 1.118 | 11.307 | 90 |
| Count adaptive / four rounds | 0.992 | 0 | 0 |
| Timing feedback .5 s | 1.109 | 4.248 | 34 |
| Timing feedback 1 s | 1.115 | 4.494 | 32 |

This supports actual native CPU task parallelism in 11 variants and specifically
prefill/decode parallel execution in sampled windows for 10. Prefill priority
mostly exploited same-phase parallelism: its very short cross-phase overlap
did not produce a qualifying sampled evidence window. This does not prove that
no sub-window overlap occurred. One-worker controls had zero cross-phase job
overlap and no qualifying native parallel windows.

The four-round variant left the second worker unused in this short-output
regime. A request emits its first token at final prefill, then needs only three
decode steps to reach the four-token cap. Four granted decode rounds finish it
before another prefill cycle can overlap it. Its near-serial result is therefore
a property of this workload/controller interaction, not a general verdict on
four-round scheduling for long outputs.

## CPU feedback target limits

Common warm-up calibration measured .605 s per prefill token and .693 s per
decode step. These are CPU observations, not reused GPU estimates. Feedback
still reserves an estimated serial decoder round; it was not redesigned into
a parallel-aware cost model for this screen. All measured inter-token gaps in
every case exceeded .5 s, so the .5-second target was not met on CPU. The
two-worker 1-second feedback case kept its 15 gaps below 1 s (maximum .750 s),
but took 31.37 s to complete and had 23.58 s average first-token waiting.

No GPU-speed comparison, production latency claim, confidence interval or
definitive policy ranking follows from this small CPU-specific single pass.

## Validation

- Fake-model tests covered all 24 scheduling modes and private cache ownership.
- Real-output validator checked 24 unique combinations, 120 equal four-token
  responses, prompt work conservation, no overlapping work on a request/cache,
  no overlapping jobs within a worker, nonpreemptive worker ownership, per-token
  timing identities, common metrics and 120 CSV rows.
- Mapped stream-native thread IDs were distinct; sampler completed without
  errors. Raw per-thread CPU samples and job traces are retained.
- No main GPU scheduler source changed for this experiment.

```sh
.venv/bin/python scripts/test_cpu_thread_experiment.py
.venv/bin/python scripts/validate_cpu_threads.py results/cpu-threads-20261025T185720Z/measurements.json
```
