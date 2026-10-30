# Experiment 0: stock-server pilot results

## Finding

MLX-LM 0.32.2 does not require one request to finish before another can make
progress. Two concurrent requests produced overlapping response streams in
all three pilot trials. A request arriving during another's generation also
started responding before the first finished.

## Setup

Apple M1, 8 GiB RAM; MLX 0.32.4; Llama 3.2 3B Instruct, 4-bit, revision
`7f0dc925e0d0afb0322d96f9255cfddf2ba5636e`. Offline, localhost-only stock server.
One loaded model per trial, fresh server and identical warm-up before each
trial. The sequential reference also uses the same server, with the client
delaying B until A's response completes; this controls for HTTP/server overhead.

Stock concurrency/cache settings were retained: decode capacity 32, prompt
capacity 8, prefill chunk limit 2048, prompt cache capacity 10. Only two measured
requests were active; the capacities are ceilings, not actual batch sizes.
Greedy sampling, no request seed, no speculative decoding, no KV quantization.
4-bit model weights are distinct from KV-cache quantization.

Requests used raw completions with distinct prefixes and prompts of 27 and 28
tokens as reported by the server. Both generated exactly 64 tokens, finishing
at the output cap, in every trial. All reported one cached prompt token, including
the sequential and concurrent cases. Model loading and warm-up are excluded.

## Measurements

Elapsed time is from the first client submission to the last completed stream.

| Trial | Sequential pair (s) | Concurrent pair (s) |
| --- | ---: | ---: |
| 1 | 5.366 | 3.491 |
| 2 | 5.371 | 3.018 |
| 3 | 5.137 | 2.975 |
| Mean | 5.291 | 3.161 |

The concurrent workload took approximately 40% less elapsed time than the
deliberately sequential caller in this small pilot (ratio of means: 1.67).
This is existing engine behavior, not an improvement produced by our scheduler.
It is not a broad benchmark or a result about long prompts/high concurrency.

In a separate arrival-during-generation trial:

| Event | Seconds from A submission |
| --- | ---: |
| A first nonempty content | 0.272 |
| B submitted after observing A content | 0.272 |
| B first nonempty content | 1.120 |
| A completed | 3.266 |
| B completed | 3.714 |

These are client-observed content events, not precise device execution or
per-token timestamps. B's first-content latency was about 0.848 s after its
own submission, not 1.120 s.

## Explanation from installed source

- The server checks cache merge support, absence of a draft model/request seed,
  and other eligibility conditions, then selects its `BatchGenerator` path.
- `BatchGenerator._make_batch` takes pending requests from a FIFO deque.
- `BatchGenerator._next` advances the active decode batch first. If decode
  capacity is full, it returns without prompt work. Otherwise, it admits pending
  requests up to available capacity, moves ready requests to generation, and
  processes a bounded prompt chunk before the next iteration.
- Decode and prompt work are separate operations in this loop. Merely identifying
  both phases in one iteration does not show simultaneous execution on the GPU.

This establishes that the stock engine already has phase-aware admission and
continuous batching logic. A custom scheduler must be defined as a change to
this existing policy, rather than presenting batching or phase awareness alone
as a new contribution.

## Limits and verification

- Seven trial executions completed, with fourteen successful measured responses.
  Each had usage metadata, an end-of-stream marker, 64 completion tokens, and
  finish reason `length`; server logs contained no `ERROR` or traceback matches.
- HTTP timing proves concurrent servicing, not exact joint-batch membership or
  GPU kernel overlap. The engine was not modified or instrumented in this pilot.
- A's generated text had two variants across the runs despite greedy sampling;
  B's text was identical. Greedy outputs need not be bit-identical across batch
  shapes. We have not done a deterministic pause/resume correctness experiment.
- No peak-memory/utilization measurements were collected. Startup readiness is
  not a device-performance measurement. Single-machine, short-prompt results
  cannot establish fairness, starvation, or tail-latency behavior.

## Reproduce and evidence

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/baseline_requests.py --repetitions 3
```

Requires a host session with Metal and localhost access. No new packages or
model downloads. Script closes its own server after each trial.

- Raw events, text, usage, commands:
  `../results/baseline-20261024T231901Z/measurements.json`
- Stock server logs: same results directory, one log per trial.
- Installed source: `.venv/lib/python3.11/site-packages/mlx_lm/server.py`
  (`_is_batchable`, `_generate`) and `generate.py` (`BatchGenerator._next`).
- Results directory is ignored by Git; this summary retains key findings in
  project documentation.

Next proposed investigation: introduce a long prefill while another request
decodes and measure its effect on ongoing stream gaps and first-content latency.
