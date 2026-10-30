# Experiment 6: adaptive prefill budget and decode-round sensitivity

Question: does a decoder-count-based prefill budget improve the latency
trade-off versus fixed chunks? Does returning to prefill less often help?

Use the same common unbatched executor and five fixed prompts, all ready at
zero; 32 generated tokens per request, greedy, independent caches. Three
trial blocks, seeded shuffled order, common warm-up/cache reset. No downloads.

Every cycle runs one prefill chunk from the next waiting prefill request, then
one decode step for each ready decoder, including any newly completed prefill.
When no prefill remains, continue decoder rounds until all requests finish.
Rotate eligible requests; model calls are sequential, not CPU-per-request.

Compare fixed budgets 128, 256 and 512 with an adaptive budget: 512 if no
decoder is ready, 256 for 1–2 decoders, 128 for at least 3. Count decoders just
before prefill. Include an adaptive variant using four complete decoder rounds
between prefill chunks, to test the user's concern about frequent alternation.
All fixed controls use the same one-round cycle, so they isolate budget choice.
The four-round variant changes a second scheduling parameter deliberately.

Collect TTFT, completion latency, TPOT, maximum gaps, makespan and output
throughput. Count phase changes and work units; record measured prefill and
decode service time and residual host time outside synchronized work units.
These counters do NOT measure hardware context-switch cost; service time also
includes Python dispatch, synchronization, and device work. No GPU profiler.

Run offline on the existing Metal-enabled host:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/adaptive_comparison.py
```

Replay queues and budget/round choices independently, verify output tokens,
work conservation and timing identities, then document means and sample SDs.
Finite all-at-zero five-request trials are exploratory; no universal winner,
starvation guarantee, batching speedup or optimal threshold claim follows.
