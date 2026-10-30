# Experiment 2: prefill chunk-size sweep

Status: completed, 30 main trials. Results: `../docs/CHUNK_SIZE_RESULTS.md`.

Question: with A already generating, how does the prefill work budget change
A's visible pauses, newcomer first-content latency, and workload completion?

## Design

- Chunk sizes: 2048 (stock reference), 512, 128 tokens.
- Two workload cohorts: two requests (A + B), three requests (A + B + C).
- Five trial blocks, each containing all six conditions in pseudorandom order
  (order seed 259). Thirty measured trials. A separate three-request, 2048-token
  pilot checks that the expanded workload completes; exclude it from the sweep.
- A uses the previous short list-writing prompt and produces up to 128 tokens.
  For two requests, B uses roughly 4,200 prompt tokens. For three requests,
  B and C each use roughly 2,100 prompt tokens, keeping total new prompt work
  similar. Each newcomer produces up to 16 tokens. An initial pilot with two
  4,200-token newcomers timed out after prefill; excluded from the sweep.
  The newcomer prompts differ in their initial labels. Verify exact prompt/cache
  counts using server usage rather than assuming identical token lengths.
- Newcomers are released together after observing A's eighth nonempty content
  event. Record actual submission offsets and check arrivals precede A completion.
- Same model/revision, greedy sampling, no request seed, offline local server.
- Fresh server and identical warm-up for every trial. Stock inference settings
  retained except explicit `--prefill-step-size`. Batch capacities are unchanged.
- Only one server/model instance at a time; no new packages or model downloads.

The budget is a per-sequence prompt chunk bound in the engine's prompt batch,
not a global cap across all requests. A batch with two prefilling requests can
therefore process approximately twice that many prompt tokens in an iteration.
Compare sizes within each cohort; total offered work differs between cohorts.

## Outcomes

Retain request timelines, streamed text, server usage, finish reasons, and logs.
Summarize within each cohort/size:

- A's largest adjacent content-event gap and request latency.
- Mean newcomer first-content latency per trial, preserving each request's value.
- Total workload makespan and generated-token throughput based on actual counts.
- Five trial values, mean, median, sample standard deviation, and observed range.

Treat five repeats on one Mac as exploratory evidence. No claims of a universal
optimal size, high-load fairness, hardware overlap, or statistical certainty.
Compare throughput only under the same cohort and output limits. Do not call
client content-event gaps per-token GPU latency. Pre-fill work and delayed
output delivery can both contribute, as noted in Experiment 1.

## Execution

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/chunk_size_sweep.py --pilot-only
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/chunk_size_sweep.py --repetitions 5
```

Requires Metal and localhost access. Pilot and sweep use distinct results
directories; exclude the pilot from aggregate statistics. Peak device memory,
swap, energy, and GPU kernel activity are not measured by this harness.
