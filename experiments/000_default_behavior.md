# Experiment 0: default handling of multiple inference requests

Status: short-prompt pilot completed. See `../docs/BASELINE_RESULTS.md`.
Two requests were tested sequentially/concurrently (three trials each), plus
one arrival-during-generation trial. Four-request and long-prompt cases remain
planned. `../scripts/baseline_requests.py` implements the completed subset.

## Question

How does the selected, unmodified inference engine handle multiple requests
without our custom scheduler? Do requests queue, make interleaved progress, or
enter execution batches? Can a newly arriving request progress while another
request is generating?

## Baselines

| Case | Caller behavior | Purpose |
| --- | --- | --- |
| Sequential reference | Issue the next request after the preceding response finishes | Measure deliberate serialization |
| Stock server | Concurrent streaming clients call one unmodified engine server | Observe existing admission/batching behavior |

The sequential case is a reference, not a claim about the engine's only possible
behavior. Use the same model and engine version for both. Keep one loaded model
per run. A threaded HTTP listener alone is not proof of batched inference.

## Small initial workload

1. Single request for a functional and warm-up check.
2. Two short prompts submitted together; then four if memory permits.
3. One long prompt plus one short prompt submitted together.
4. Submit a second request after observing the first request's streamed output.
   Record the actual submission offset rather than pretending it was fixed.

Create the actual trace after choosing the model/tokenizer. Measure token counts;
do not use character counts as token counts. Use distinct prompt prefixes to
reduce unintentional prefix-cache reuse. Keep output limits small initially.

## Controls

- Pin package versions, model revision, quantization, and tokenizer/template.
- Use equivalent prompt content and generation settings in both cases.
- Start with greedy sampling, no speculative decoding, and text-only inputs.
- Confirm batch eligibility for the selected release and model. Record any
  setting that disables batching; a nonbatchable run is a separate condition.
- Record all stock server defaults. If memory forces lower concurrency limits,
  record that configuration as a constrained stock baseline, not untouched defaults.
- Separate model loading and warm-up from measured request servicing.
- Reset prompt-cache state between comparable trials where feasible; otherwise
  report it. Do not compare a cold sequential case with a warm batched case.
- Reuse identical traces and repeat runs after the functional pilot succeeds.

## Measurements

Record monotonic timestamps for client submission, first nonempty content event,
subsequent streaming events, and completion/error. A streamed event can contain
multiple tokens or no content: call these content events, not per-token timestamps.
Record server-reported token counts where available and verify their definition.

- Client-observed time to first content = first content - submission.
- Request latency = completion - submission.
- Workload throughput = total generated tokens / workload makespan, with the
  makespan from first submission to last completion.
- Record memory method/scope (process versus framework versus whole system),
  errors, EOS behavior, and actual generated lengths.

Client first-content timing includes transport and buffering; distinguish it
from engine-measured time-to-first-token. Only report phase boundaries or batch
membership when engine logs/counters provide evidence. If available, collect
those without changing scheduling logic. GPU profiling is a later step if needed.

## Interpretation

- A later request progressing before an earlier request completes establishes
  concurrent servicing, not necessarily a joint batch or GPU execution overlap.
- Server-side batch evidence establishes batching, not automatically simultaneous
  prefill and decode kernels. Mark hardware overlap unknown without a device trace.
- Serialization may result from request options, model support, or engine policy;
  inspect settings before attributing it to model behavior.
- Existing batching means custom policies must be compared against that stronger
  baseline as well as the sequential reference.

## Entry gate

Before executing: obtain approval for exact package/model choices and estimated
disk costs, install only what is approved, verify hardware/memory, and pin the
environment. Installation/model approval and smoke verification are complete
for the selected Llama 3.2 3B setup; new downloads still require approval.
