# Metrics and Aggregation

For the traditional policy pilots, every request arrives at time zero. The
executor records completed computation/available generated-token timestamps.
These are internal engine metrics, not HTTP-visible content-event measurements.

Let a = arrival, f = first generated token available, l = last generated token
available, c = request completion, and N = generated token count.

| Metric | Definition | What it explains |
| --- | --- | --- |
| Time to first token (TTFT) | f - a | How long until a request begins generating an answer; includes queueing and prefill |
| End-to-end latency / turnaround | c - a | How long until its whole response is complete |
| Time per output token (TPOT) | (l - f) / (N - 1), N > 1 | Average spacing of output tokens after the first; includes waiting between scheduled turns |
| Largest token gap | max adjacent token timestamp difference | The request's largest generation pause |
| First-dispatch delay | first work-unit start - a | How long until the scheduler first gives it any work, often prefill |
| Executor waiting (residual) | (c - a) - sum of its measured work-unit durations | Time not inside that request's recorded work units; includes scheduling/host overhead, not an OS CPU-wait measurement |
| Workload makespan | last request completion - earliest arrival | Time until all requests finish |
| Output throughput | total generated tokens / workload makespan | Completed output work per second, including prefill and scheduling cost |
| Worst request TTFT | largest TTFT among the five requests | The slowest start in this small batch; not a reliable population p95/p99 |

Do not call TTFT the time until a job is first scheduled. A request may already
have received several prefill turns before it emits its first token. Do not call
workload output throughput decode-only tokens per second. TPOT under RR includes
other requests' turns and therefore need not reflect slower individual GPU calls.

## Aggregation

First calculate each request's metric, average the five requests within each
trial, then average the three trial values for each policy. Makespan and output
throughput are calculated per trial, then averaged. The JSON summary includes
sample standard deviation and observed range. Per-request CSV preserves the
individual values. Do not treat 15 requests as 15 independent repeat trials.

The five-request pilot uses fixed 32-token caps and respects EOS. Observed all
requests reached 32 tokens; no padding or invented completion timestamps.
Maximum-gap summaries average per-request maxima, unlike earlier experiments
that focused only on A. Earlier HTTP experiments measured nonempty content
events, which can contain multiple tokens; their gaps must not be directly
pooled with these internal token intervals.

## Example explanation for slides

"A policy can give every request its first token sooner while making individual
responses finish later. TTFT measures the first effect, completion latency the
second, and throughput tells us whether the whole workload finishes faster."

## Matched native/custom comparison (Experiment 8)

Token availability is observed at native `BatchGenerator.next` return or at
custom synchronized work-unit completion. Tokens returned together by native
share a timestamp. Final output-token availability defines output completion;
the final token across requests defines makespan. Post-response native
lookahead/drain is recorded separately, outside these response metrics.

Earlier experiments used sample-materialization timestamps or HTTP content
events; keep their results separate. Cross-executor first-dispatch and residual
service-wait metrics are omitted because native batches cannot be assigned
per-request service time using the custom executor's accounting convention.
