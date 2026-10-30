# Experiment 1: long-prompt interference with an ongoing response

## Question and finding

Can a new long prompt delay the output of a request already generating?
Yes, in this stock-server pilot the long arrival produced large visible output
gaps in the existing response in all three repeated trials.

This motivates testing scheduling budgets; it does not establish that the
extra prompt work is avoidable, that the engine is inefficient, or that our
eventual policy will outperform it.

## Measured setup

Apple M1, 8 GiB RAM; MLX-LM 0.32.2, MLX 0.32.4; local Llama 3.2 3B Instruct
4-bit at revision `7f0dc925e0d0afb0322d96f9255cfddf2ba5636e`.

Three conditions, three trials each, with condition order rotated across trials:

1. A generates alone.
2. A generates; B arrives with a short prompt.
3. A generates; B arrives with a long prompt.

A is capped at 128 output tokens. B arrives after A's eighth nonempty content
event and is capped at 16 output tokens. All responses reached their output
caps. Server-reported prompt counts: A 27 tokens, short B 11, long B 4,219.
Every request reported one cached token, so long B had 4,218 uncached tokens.
The long prompt is repetitive synthetic reference words, not a natural document.

One stock model/server per trial; identical warm-up; raw completions; greedy
sampling; no seed. Decode concurrency 32, prompt concurrency 8, prefill step
size 2048, and prompt cache capacity 10 were unchanged. Startup and warm-up
are excluded from latency. No new packages or models downloaded.

## Results

Largest gap is the maximum interval between adjacent nonempty content events
in A's HTTP stream. The table averages each trial's largest gap; it is NOT a
mean per-token latency.

| Condition | Mean of A's largest gaps (s) | Mean A request latency (s) | Mean B first-content latency (s) |
| --- | ---: | ---: | ---: |
| A alone | 0.097 | 5.379 | N/A |
| Short B arrives | 0.198 | 5.576 | 0.799 |
| Long B arrives | 8.771 | 23.016 | 18.102 |

Per-trial largest gaps in A:

| Trial | Alone (s) | Short arrival (s) | Long arrival (s) |
| --- | ---: | ---: | ---: |
| 1 | 0.090 | 0.241 | 8.794 |
| 2 | 0.085 | 0.171 | 8.766 |
| 3 | 0.116 | 0.181 | 8.755 |

B was submitted while A was still active in every two-request trial. Long B
began responding before A completed; A was not simply allowed to finish first.

## Source/log interpretation

Stock logs show long B's uncached prompt progressing through 2048/4218,
4096/4218, 4217/4218, then 4218/4218 tokens. The large client-visible gaps are
consistent with the time spent in the large prefill chunks.

Installed `BatchGenerator._next` advances decode, then does prompt work before
returning responses. The server delivers those generation responses after
`next()` returns. Consequently, prefill can delay delivery of an already
computed decode result as well as the next decode turn. We have not separated
these effects quantitatively or traced hardware execution.

These are output-stream delays, not proof of GPU idling, GPU preemption, or
simultaneous prefill/decode kernels. The new request also has a decode phase;
the short-arrival control helps identify the added effect of the long prompt
but is not a perfect isolation of every internal operation.

## Why this matters for the project

Our scheduler will choose which ready work receives execution capacity and how
much work it gets per turn. Candidate policies include finishing prefill for
a bounded group first, favoring existing decode, and interleaving smaller
prefill chunks with decode turns. Batch membership and memory admission are
also policy choices. Prefill within a request must precede its decode, but
independent requests can be at different phases.

The stock engine already makes these choices. We must compare alternative
policies against it, measuring first-content delay, stream gaps, latency,
throughput, and fairness. Prioritizing all new prefills indefinitely can starve
decode; prioritizing decode indefinitely can starve new prompts. No one policy
is established as best by this experiment.

Next proposed controlled change: vary only the prefill chunk budget on the
same mixed workload and measure whether smaller chunks reduce A's largest
gaps, how B's first-content latency changes, and what overhead is introduced.
That is a budget experiment, not yet a comparison of all scheduling algorithms.

## Evidence and limits

- Runner: `scripts/prefill_interference.py`, reusing the baseline HTTP harness.
- Protocol: `experiments/001_prefill_interference.md`.
- Raw events/text/usage/commands: `results/prefill-interference-20261024T232554Z/measurements.json`.
- Per-condition server logs in the same directory, ignored by Git.
- Nine trials; fifteen successful measured responses. A always generated 128
  tokens; B always generated 16 when present. A's text had two variants across
  trials, so do not claim bit-identical output across batch conditions.
- Corrected a reporting-only overlap flag for the three A-alone rows: a
  single request cannot overlap another request. Timing and usage data were
  unchanged; the reusable helper now checks that at least two requests exist.
- Content events may include multiple tokens. Client buffering and scheduling
  contribute to the gaps. No per-token GPU trace, peak-memory, or utilization
  metrics were collected. Conclusions are limited to this small synthetic
  workload and configuration.
