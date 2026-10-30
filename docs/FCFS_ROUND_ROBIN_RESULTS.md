# Experiment 3: FCFS versus Round Robin

## Design

Five fixed prompts, three trials for each policy (six runs, 30 responses).
All requests are ready at time zero; FCFS ties use the fixed R1..R5 order.
Prompt lengths are 860, 17, 370, 18, and 221 tokens. A long first request makes
head-of-line waiting visible; this order is not representative of every workload.
Every request generated exactly 32 tokens with finish reason `length`.

One shared local Llama 3.2 3B Instruct 4-bit model, pinned revision
`7f0dc925e0d0afb0322d96f9255cfddf2ba5636e`, on Apple M1 with 8 GiB RAM.
MLX-LM 0.32.2, MLX 0.32.4. Greedy sampling, independent caches per request,
no prefix-cache reuse, no new downloads. Tokenization/model loading excluded.
The model stays loaded; request caches reset and an identical tiny warm-up
precedes each run. Trial order: FCFS/RR, RR/FCFS, FCFS/RR.

## Exact policies and execution layer

- FCFS: run one request through all prefill and generation before the next.
- Round Robin: rotate after at most 128 prefill tokens or one decode step.
- Both use the same direct model-call executor, synchronization, and chunk size.
  Each request has its own KV cache and pending generated token. The final
  prefill operation supplies the first generated token's scores; it is recorded
  as the first token rather than adding a fake decode step.
- There is NO cross-request batching and NO HTTP serving in this policy-isolation
  pilot. This is not an implementation of batching-aware RR or a direct timing
  comparison with the stock-server experiments. GPU tensor operations are still
  parallel internally; interleaving requests is not proof of simultaneous GPU
  execution. Stock continuous batching remains a separate, stronger reference
  for future policy evaluation.
- Turns are cooperative work units, not equal wall-clock time slices. Prompt
  chunks cost more than individual decode steps. No kernel/OS scheduler changes.

## Results

Each result is averaged over three trials; the first two columns first average
over the five requests in a run. All times are measured from arrival at zero.

| Policy | Mean first-token time (s) | Mean request completion latency (s) | All five complete (s) | Output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| FCFS | 6.585 | 7.748 | 11.423 | 14.008 |
| Round Robin | 2.953 | 11.192 | 11.436 | 13.992 |

Round Robin reduced mean first-token time by about 55% here, while increasing
mean completion latency by about 44%. Total completion time and output rate
were effectively similar in this small sample. Do not declare one policy best
without specifying whether early response or completion latency matters.

Per-request averages:

| Request | Prompt tokens | FCFS first token | RR first token | FCFS complete | RR complete |
| --- | ---: | ---: | ---: | ---: | ---: |
| R1 | 860 | 3.076 | 6.195 | 4.269 | 11.436 |
| R2 | 17 | 4.419 | 0.582 | 5.548 | 10.981 |
| R3 | 370 | 6.928 | 3.911 | 8.091 | 11.282 |
| R4 | 18 | 8.253 | 1.161 | 9.407 | 11.056 |
| R5 | 221 | 10.247 | 2.916 | 11.423 | 11.207 |

FCFS lets earlier requests complete without interruption but delays requests
behind them. RR starts four of the five responses earlier, with R1 starting
later; afterward they share turns and tend to finish near one another. This
is the scheduling tradeoff we wanted to observe, not a throughput speedup.

Trial values:

| Trial | FCFS mean first token | RR mean first token | FCFS makespan | RR makespan |
| --- | ---: | ---: | ---: | ---: |
| 1 | 6.668 | 2.958 | 11.525 | 11.413 |
| 2 | 6.547 | 2.955 | 11.404 | 11.340 |
| 3 | 6.540 | 2.945 | 11.340 | 11.554 |

## Verification and limits

- A separate two-request pause/resume check compared token sequences under
  FCFS and RR before timing. It passed. In the main experiment, each of the
  five requests also produced identical token sequences across all six runs.
  This establishes correctness for these cases, not all models/prompts.
- All six runs had five completed responses, 32 tokens each, valid event
  timestamps, and 169 work units each (14 prefill units + 155 decode units).
- Full traces retain request selection, phase, input size, and start/end times;
  raw tokens/times/text are saved per request. No device-memory/thermal/kernel
  activity measurements, no statistical claim from only three repeats.
- No stochastic arrivals or starvation test. Five synthetic requests all ready
  together and one fixed ordering limit generalization. Prompt/output lengths,
  RR quantum, batching, and arrival patterns may change the tradeoff.
- These are engine-observed generated-token timings; prior server experiments
  used HTTP nonempty content-event timings. Do not directly pool the metrics.

## Artifacts

- Runner: `scripts/fcfs_round_robin.py`.
- Protocol: `experiments/003_fcfs_round_robin.md`.
- Raw: `results/fcfs-rr-20261025T004326Z/measurements.json` (Git-ignored).
- Command: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/fcfs_round_robin.py`.

This is the requested initial FCFS/RR comparison. No adaptive or phase-priority
policy was added in this stage.
