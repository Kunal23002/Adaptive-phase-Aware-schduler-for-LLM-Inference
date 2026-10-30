# Experiment 5: explicit phase allocation

Question: with the same chunk size, how does selecting prefill versus decode
change first-token delay, output smoothness, and request completion?

Run offline with the existing environment and model:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/phase_policy_comparison.py
```

- Five fixed prompts from `scripts/five_prompt_workload.py`, all arriving at zero.
- Three trial blocks, four policies per block; seeded shuffled policy order.
- Same Llama 3.2 3B Instruct 4-bit, 128-token prefill chunks, greedy output
  capped at 32 tokens, EOS respected, independent request KV caches.
- Shared direct-call executor; no HTTP, cross-request batching, or overlapping
  model calls. Common four-token warm-up before each measured run.
- Round Robin rotates requests after one prefill chunk or one decode step.
- Prefill priority selects prefill whenever any prompt work remains.
- Decode priority selects decode whenever any decoding request is ready.
- Balanced phases alternates one prefill chunk and one decode step when both
  are ready, otherwise serves the available phase. Starts with prefill.
- Phase policies rotate requests within the selected phase. Alternation is in
  work units, not equal wall-clock time. No adaptive budget is implemented.
- Final prefill produces the first token; priority over later decode work does
  not postpone that first token until all prompts have finished prefill.

Collect per-request TTFT, completion, TPOT, maximum token gap, first dispatch,
and residual executor waiting; also workload makespan and output throughput.
Aggregate five requests within each run, then the three runs per policy.
Store individual measurements, traces, sample SDs and a 60-row CSV.

Check short-prompt output equivalence against FCFS before timing; validate
phase choice and queue order; independently reconstruct measured traces and
compare generated tokens across all runs afterward.

This isolates scheduling trade-offs, not a comparison with the stock batched
server. Finite all-at-zero arrivals cannot establish starvation resistance,
load-dependent adaptivity, or production tail-latency behavior.
