# Experiment 2: prefill chunk-size results

## Finding

Smaller prefill turns substantially reduced the largest visible pauses in an
existing response. The effect appeared in every paired trial block, for both
tested workload cohorts. The smallest tested setting, 128, produced the smoothest
output by this metric. A 512-token budget had slightly lower mean newcomer
first-content latency. Throughput/completion differences were much smaller than
the pause reductions; five repeats do not establish a universal optimum.

These are stock MLX-LM configuration experiments, not a new scheduling algorithm.

## Setup and workload

- Apple M1, 8 GiB RAM; MLX-LM 0.32.2; MLX 0.32.4; Transformers 5.20.2.
- Llama 3.2 3B Instruct 4-bit, revision
  `7f0dc925e0d0afb0322d96f9255cfddf2ba5636e`.
- Three chunk sizes (2048, 512, 128), two workload cohorts, five repetitions:
  30 measured trials and 75 responses. All six conditions run in each trial
  block with pseudorandomized order (ordering seed 259, no inference seed).
- A: 27 prompt tokens, output cap 128 tokens. After its eighth nonempty content
  event, release the newcomer request(s).
- Two-request cohort: one newcomer, B, with 4,219 prompt tokens.
- Three-request cohort: two newcomers, B and C, with 2,119 and 2,120 prompt
  tokens. This keeps the total arriving prompt work similar, but changes its
  distribution. Do not attribute differences between cohorts solely to count.
- Each newcomer generates 16 tokens. Every measured response reached its cap;
  every request reported one cached prompt token. Maximum B/C submission-time
  separation in the three-request cohort was under 5 ms.
- Fresh offline localhost server and identical warm-up per trial. No new
  packages/models. Only `--prefill-step-size` varies within each cohort.
- Stock decode capacity 32, prompt capacity 8, and cache capacity 10 retained.
  The prompt chunk bound applies per sequence, not globally across the batch.
- All measured servers were closed by the harness after their trials.

## Visible output pauses

Each trial contributes A's largest adjacent HTTP content-event gap. Values
below summarize those five maxima, not average per-token latency. Units: seconds.

| Total requests | Chunk tokens | Mean largest gap | Sample SD | Observed range |
| --- | ---: | ---: | ---: | ---: |
| 2 | 2048 | 9.225 | 0.412 | 8.674-9.635 |
| 2 | 512 | 2.424 | 0.144 | 2.228-2.599 |
| 2 | 128 | 1.174 | 0.081 | 1.096-1.275 |
| 3 | 2048 | 16.679 | 1.645 | 15.202-19.314 |
| 3 | 512 | 4.217 | 0.348 | 3.848-4.763 |
| 3 | 128 | 1.089 | 0.064 | 1.010-1.182 |

Relative to the newly measured 2048 reference, 128 reduced the mean largest gap
by approximately 87% in the two-request cohort and 93% in the three-request
cohort. Both smaller settings beat the corresponding 2048 trial's maximum gap
in all five trial blocks, within each cohort. This is an observed consistency
check, not a statistical guarantee for other workloads.

## Newcomer waiting and workload completion

All values are means over five trials. For three requests, average B/C
first-content latency within each trial before averaging the trials. Throughput
is the mean trial generated-token rate; do not pool cohorts with different
input distributions/output totals.

| Total requests | Chunk tokens | Newcomer first-content latency (s) | Workload completion (s) | Output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| 2 | 2048 | 19.065 | 23.804 | 6.059 |
| 2 | 512 | 18.687 | 23.321 | 6.187 |
| 2 | 128 | 19.737 | 23.512 | 6.134 |
| 3 | 2048 | 18.361 | 23.506 | 6.848 |
| 3 | 512 | 17.316 | 22.387 | 7.169 |
| 3 | 128 | 17.825 | 22.374 | 7.162 |

A finished last in these trials, so its request latency equals workload
makespan. First-content latency is measured from each newcomer's own submission.
The modest mean differences in newcomer latency are accompanied by variability
(sample SD approximately 0.84-1.71 s across conditions); do not confidently rank
512 versus 128 for waiting time from these means alone.

Practical interpretation: 128 produced much smoother ongoing output without a
large observed workload-completion penalty relative to 512 here. That does not
mean it eliminates prompt waiting, or that 128 is optimal at different prompt
lengths, output lengths, concurrency, hardware, or memory pressure.

## Pilots, failure, and limitations

An initial three-request pilot with two ~4,200-token arrivals timed out after
prefill; streaming clients did not complete within their 120-second timeout.
Cause is unknown; no memory/swap/device trace was captured, so do not call it
an OOM. Its log is preserved in `results/chunk-sweep-20261025T000742Z/`.

The revised three-request pilot (two ~2,100-token arrivals) completed in
21.639 s, with a largest A gap of 15.212 s. It is preserved in
`results/chunk-sweep-20261025T001115Z/`. Both pilots are excluded from main
statistics. No main-sweep trials failed or were dropped.

Additional limits:

- Content events can contain multiple tokens; HTTP buffering contributes to
  gaps. The server's delivery order can delay already-computed decode results
  behind prompt work. No claim about simultaneous GPU kernels or GPU idle time.
- No peak-memory, swap, utilization, energy, or thermal measurements. System
  load and temperature were not controlled; run-to-run variation is retained.
- Synthetic repetitive prompts; small fixed output limits; one Mac/model.
  This does not establish starvation freedom or high-concurrency fairness.
- A's generated text had two variants across the sweep despite greedy sampling;
  output counts were controlled, but bit-identical correctness was not tested.
- This controls work granularity inside existing continuous batching. It does
  not yet compare FCFS/Round Robin/prefill-first/decode-first/adaptive policies.

## Reproduction and evidence

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/chunk_size_sweep.py --repetitions 5
.venv/bin/python scripts/summarize_chunk_sweep.py results/chunk-sweep-20261025T001156Z/measurements.json
```

The first command needs host Metal/localhost access and creates a fresh results
directory. Use that new path in the second command when reproducing.

- Protocol: `experiments/002_chunk_size_sweep.md`.
- Main raw events, text, usage, commands and full statistics:
  `results/chunk-sweep-20261025T001156Z/measurements.json`.
- Slide-friendly statistics: `results/chunk-sweep-20261025T001156Z/summary.csv`.
- Thirty per-trial server logs alongside the measurements; no error/traceback
  matches in the main sweep. Results are Git-ignored; this report preserves the
  main numerical findings for the research record.
- Validation checked the exact 30-condition grid, unique trials, request counts,
  timeline ordering, output limits/finish reasons, and server-log count/errors.

## Next research decision

We now have evidence that the work budget matters. The next stage can compare
explicit phase-allocation policies under the same resource limits, or test an
adaptive budget that accounts for the number of prefilling requests. Choose
which responsiveness goal matters before declaring a policy better. Neither
follow-up has been implemented or measured.
