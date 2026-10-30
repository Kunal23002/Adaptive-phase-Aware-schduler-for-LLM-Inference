# Experiment 3: FCFS versus Round Robin

Five fixed synthetic prompts, three trials per policy. All five requests are
ready at time zero; arrival-order ties are resolved R1 through R5. Mixed prompt
lengths, with a long prompt first, expose head-of-line waiting. All use the
existing local Llama 3.2 3B 4-bit model, greedy sampling, EOS handling, and a
32-token output limit.

## Policy definitions

- FCFS: serve R1 through completion, then R2, and so on. Prompt computation is
  chunked internally but the scheduler retains the same request until it finishes.
- Round Robin: rotate after at most 128 prompt tokens or one decode step.
  Final prefill produces scores for the first generated token; sample and record
  that token at this boundary rather than doing an extra fake decode operation.

Both policies use one shared model and independent per-request caches. The
execution code and work-unit synchronization are identical. This initial
comparison has no cross-request batching and no HTTP transport. It isolates
policy order; it does not replace or benchmark against stock continuous batching.
Tensor operations still use GPU parallel computation, but interleaving alone
does not establish simultaneous execution of requests on GPU hardware.

## Controls and checks

Tokenize once before timed trials; reset request caches between runs. Keep the
model loaded, use an identical short warm-up before each run, and alternate
policy order across trial blocks. A separate tiny two-request test compares
FCFS versus interleaved token sequences to check pause/resume state isolation.
Record full work-unit traces and token IDs/timestamps. No prefix-cache sharing,
speculative decoding, models/packages downloaded, or adaptive policy.

These are cooperative work turns, not equal-time CPU quanta: a 128-token prefill
and one decode step have different costs. Full comparisons must retain that fact.

## Outcomes

Record first-token time from arrival, completion latency, largest token gap,
total workload completion, generated counts, finish reason, and output rate.
Keep per-request/per-trial data and ranges; three repeats are a pilot, not a
general performance claim. This experiment's engine token timestamps differ
from prior HTTP content-event measurements and must not be directly pooled.

Run offline with host Metal access:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/fcfs_round_robin.py
```
