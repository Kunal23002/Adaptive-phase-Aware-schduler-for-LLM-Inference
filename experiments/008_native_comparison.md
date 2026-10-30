# Experiment 8: matched native continuous batching and custom policies

Purpose: compare behavior with a practical native executor, not prove that custom
policies beat it. This complements, not replaces, the policy-isolation studies.

Use the actual installed MLX-LM `BatchGenerator`, whose documented role is native
continuous batching. Invoke `insert`/`next` directly rather than an HTTP server,
removing HTTP, chat formatting, detokenization and transport differences.

Match the five raw prompts/token IDs, arrival pattern (all ready at zero),
checkpoint/revision, greedy decoding, 32-token output cap, EOS handling,
unquantized fresh request KV caches, GPU and three shuffled trial blocks.
No shared-prefix cache reuse. Initial model load, tokenization and queue/cache
creation are excluded for both paths. Same four-token warm-up/cache reset.

Measure native at default 2048-token chunks and at 128. Keep native batch limits
at installed defaults (prefill 8, decode 32), so all five requests are eligible.
Custom cases: FCFS/RR/SJF/HRRN, prefill/decode priority, balanced phase alternation,
fixed128 decoder rounds, count adaptive, feedback .5 and 1 s. Total: 13 cases,
three repeats, 39 runs, 195 responses. No later arrivals or threading extension.

Observe native tokens when the public `next` call returns. Tokens returned in
one batch have the same timestamp. Observe custom tokens at synchronized
work-unit completion; the executor's existing sample-time mode remains default
for older experiments. Completion is final output-token availability for both,
not teardown. Native asynchronous lookahead drain is separately recorded and
excluded from response completion. Finish every drain before the next case.

Report TTFT, output-completion latency, TPOT, per-request largest gap, worst gap,
workload makespan, output throughput and gap fractions. Keep raw timings,
token IDs, traces and sample SD/median across trials. Run a small output check
before full trials and validate all main observations/metric identities.

This is a **whole-executor comparison**: native batching, padding, batch logprob
work and asynchronous lookahead differ from the custom unbatched synchronized
loop. The native API can delay visible tokens until other work within `next`
finishes. No pure policy-attribution, hardware-overlap or production-load claim.
Do not silently exclude timing outliers or change a workload after seeing scores.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/native_comparison.py
```
