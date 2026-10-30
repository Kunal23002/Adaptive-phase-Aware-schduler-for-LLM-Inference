# Experiment 4: traditional policies and presentation metrics

## Policies researched and selected

Added Shortest Job First (SJF) and Highest Response Ratio Next (HRRN), then
remeasured FCFS/Round Robin in the same session. These are traditional policy
baselines, not continuous-batching variants or new phase-priority algorithms.

- [OSTEP CPU scheduling](https://pages.cs.wisc.edu/~remzi/OSTEP/cpu-sched.pdf)
  describes FCFS, SJF, RR and response/turnaround objectives.
- [Waterloo CS350 scheduling notes](https://student.cs.uwaterloo.ca/~cs350/W07/notes/fullnotes.pdf)
  describe nonpreemptive HRRN using waiting and estimated service. We explicitly
  use arrival-order ties, rather than the notes' shortest-service tie-break.
- [Illinois scheduling coursebook](https://cs341.cs.illinois.edu/coursebook/Scheduling)
  also covers priority/SRTF candidates. These need meaningful priorities or
  later arrivals for a useful separate comparison in this project.

## Controlled setup

Five synthetic prompts (860, 17, 370, 18, 221 tokens), three trials per policy:
12 runs and 60 responses. All requests ready at zero, tie order R1..R5. Output
cap 32 tokens; every response reached 32. Fresh independent request caches,
greedy sampling, identical tiny warm-up, shuffled policy order within each
trial block (order seed 259, no inference seed). One shared local model remains
loaded; tokenization and model load excluded. Existing Apple M1 8 GiB setup,
MLX-LM 0.32.2/MLX 0.32.4, same pinned Llama 3.2 3B 4-bit revision.

All policies use the same synchronized direct-call executor with a 128-token
prefill work unit and a one-step decode work unit. No HTTP or cross-request
batching. Therefore this isolates scheduling order and does not establish an
improvement over the stock server or compare directly with earlier HTTP metrics.

### Exact policy definitions

- FCFS: nonpreemptive, input order, completing one request before the next.
- RR: rotate after one work unit; this is cooperative work-unit RR, not an
  equal-time OS quantum. Prefill and decode operations have unequal costs.
- SJF: nonpreemptive, shortest prompt-based estimated service first. Score is
  prompt length plus common output allowance; this ranks by prompt length here.
  Actual future output/runtime is unknown; the proxy is not an oracle.
- HRRN: nonpreemptive, select maximum `1 + waiting / proportional size proxy`.
  The first dispatch has all scores tied at 1; arrival order selects R1.
  Later, equal waits among unstarted requests make shorter estimated jobs win.
  Any common positive conversion of proxy units to time leaves the choices
  unchanged in this batch. Numeric scores are not calibrated runtime estimates.

SJF order was R2,R4,R5,R3,R1. HRRN order was R1,R2,R4,R5,R3. HRRN's result is
strongly dependent on the initial tie-break in this all-at-once workload: a
shortest-job tie-break would make it identical to SJF. This pilot does not test
the benefit of aging against continuing arrivals or starvation prevention.

## Measured results

Calculate request metrics, average across five requests per trial, then average
the three trial means. Makespan and throughput are trial-level quantities.
The JSON also records sample SD and observed range for every aggregate metric.

| Policy | Mean TTFT (s) | Mean end-to-end (s) | Mean TPOT (ms/token) | All five complete (s) | Output tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| FCFS | 6.570 | 7.734 | 37.6 | 11.421 | 14.009 |
| Round Robin | 2.957 | 11.204 | 266.0 | 11.454 | 13.970 |
| SJF (prompt-size proxy) | 4.205 | 5.363 | 37.3 | 11.325 | 14.128 |
| HRRN (arrival-order ties) | 6.217 | 7.397 | 38.1 | 11.452 | 13.972 |

Additional measured metrics:

| Policy | Mean first-dispatch delay (s) | Mean executor waiting residual (s) | Mean per-request largest token gap (s) | Mean worst-of-five TTFT (s) |
| --- | ---: | ---: | ---: | ---: |
| FCFS | 5.450 | 5.451 | 0.043 | 10.269 |
| Round Robin | 0.636 | 8.914 | 0.959 | 6.198 |
| SJF | 3.098 | 3.099 | 0.041 | 10.120 |
| HRRN | 5.107 | 5.107 | 0.051 | 10.284 |

## Interpretation for the presentation

- RR had the lowest mean TTFT and worst-of-five TTFT: most requests started
  responding earlier. It had longer completion latency and token spacing
  because requests waited between turns. A larger TPOT does not mean the GPU's
  individual decode computation became seven times slower.
- SJF had the lowest mean completion latency in this fixed workload. It serves
  short requests before the first long request, which can still wait a long
  time for its first token. This is not evidence it wins for every arrival or
  output-length distribution, or that prompt length perfectly predicts service.
- HRRN improved mean completion over FCFS here but starts with R1 due to the
  specified tie-break. Do not claim these results demonstrate aging benefits.
- Output throughput is around 14 tokens/s for all four. This is primarily a
  latency-distribution comparison, not evidence of a substantial throughput
  speedup. Three repeats on one small workload are exploratory.

## Metric definitions and artifacts

See `docs/METRICS.md` for formulas, aggregation, limitations, and an explanation
of TTFT versus first dispatch. TTFT includes waiting and prefill; turnaround
includes the entire response. Waiting residual subtracts recorded work-unit
time from response latency; it is not kernel CPU waiting time. TPOT includes
interleaving delays. Worst-of-five is not a population p95/p99.

- Protocol: `experiments/004_traditional_policies.md`.
- Runner: `scripts/traditional_policy_metrics.py`.
- Stable workload: `scripts/five_prompt_workload.py`.
- Raw traces/tokens/timings/summary statistics:
  `results/traditional-policies-20261025T004919Z/measurements.json`.
- Presentation export (60 per-request rows):
  `results/traditional-policies-20261025T004919Z/per_request_metrics.csv`.
- Execute with offline environment variables using the project Python; host
  Metal access is required. No packages or models were downloaded.

## Verification

Validated all 12 unique policy/trial combinations, five responses each, 32
tokens and `length` finish reason, 169 work units per run, ordered timestamps,
waiting-time identities, and 60 CSV data rows. Traces matched FCFS/SJF/HRRN
nonpreemptive ordering and RR rotation. Each request produced identical token
sequences across all 12 runs. Stable workload generator matches recorded prompts.
No device-memory, thermal, energy or GPU-kernel-overlap measurements.

## Other traditional candidates (not measured)

SRTF with staggered arrivals, externally assigned priority scheduling, and
[MLFQ](https://pages.cs.wisc.edu/~remzi/OSTEP/cpu-sched-mlfq.pdf) are reasonable
later baselines once their estimators, priorities/quanta and workload are
specified. Do not present them as tested. Continuing arrivals would also make
the distinction between HRRN and SJF more informative than this fixed batch.
