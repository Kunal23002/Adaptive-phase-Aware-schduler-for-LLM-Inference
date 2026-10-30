# Experiment 1: incoming prefill versus ongoing decode

Question: does admitting a long prompt cause a larger pause in an existing
response than admitting a short prompt? This tests stock scheduling, not a
custom policy or GPU preemption.

## Protocol

- Same local Llama 3.2 3B 4-bit model, pinned revision, and installed MLX-LM 0.32.2.
- Fresh unmodified server and identical warm-up before every condition/trial.
- A: short prompt requesting a long list, maximum 128 generated tokens.
- B: submit after A's eighth nonempty streamed content event; max output 16 tokens.
- Conditions: A alone, A plus short B, A plus long B. Three trials per condition
  with rotated order. Both two-request cases launch B at the same event count,
  not an assumed fixed time. No request seed; greedy sampling.
- Long B contains 600 repetitions of reference words, followed by the same
  question as the short control. Both prompts start with Birch, different from
  A's Amber and warm-up's Cedar. Record actual server prompt/cache token counts.
- Engine settings retained: prompt concurrency 8, decode concurrency 32,
  prefill step size 2048, cache capacity 10. Only one or two requests active.
- No internal scheduler changes, packages, datasets, or model downloads.

## Measurements and limits

Record A's nonempty content-event timestamps and calculate adjacent gaps;
compare the median and maximum with the controls. Record B's submission,
first-content latency, completion, and both requests' token usage.

The maximum gap ending after B submission includes a gap crossing the submission
boundary. It may also include effects of B's subsequent decode. Inspect logs
and timing before attributing the entire increase specifically to prefill.

Content events can contain more than one token, and HTTP buffering/scheduling
affects them. These gaps are a user-visible proxy for generation smoothness,
not exact per-token latency or GPU execution time. Repetitive synthetic input
limits generalization. Device overlap and memory utilization remain unmeasured.

## Run

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/prefill_interference.py --repetitions 3
```

Requires host Metal/localhost access. Raw JSON and server logs go to a new
ignored directory under `results/`. Each trial's server is closed afterward.
