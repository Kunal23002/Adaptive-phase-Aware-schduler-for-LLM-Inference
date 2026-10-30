# Experiment 9: isolated CPU-stream worker screening

User requested one threading experiment across the policy families already
tested, returning results before integrating threading into the core project.
Main GPU executor and existing benchmark data remain unchanged.

## Feasibility and scope

Existing 3B 4-bit checkpoint successfully evaluated on CPU. Separate-stream
prefill/decode probe completed with matching decode tokens. CPU work is much
slower than GPU work, so this is a deliberately small **CPU-specific screening
experiment**, not a repetition of the earlier GPU workload or a robust ranking.
Five complete short prompts, four output tokens each, all ready at zero. One
shuffled pass per policy/worker count; 12 cases times 1/2 workers =24 runs.
No installation, model download, affinity/core pinning or GPU inference.

Fixed prefill budget4; count-based budgets8/4/2 for 0/1–2/3+ decoders; feedback
candidate chunks1/2/4/8, initial no-decoder budget4. Cost priors calibrated on CPU
before timed runs. Keep feedback targets .5/1 seconds as previously tested;
they may be infeasible on slower CPU hardware. This scales work units to allow
short prompts to exercise chunking; it is not an unchanged GPU parameter set.

## Execution and policy meanings

Two persistent Python workers, each with its own thread-owned MLX CPU stream.
MLX creates separate native stream workers. Assign individual prefill/decode
work units to free workers; do not create an unbounded thread per token. Fully
materialize each private request cache before handoff; at most one in-flight
job per request. Shared model weights are read-only and warmed/materialized,
including private RoPE arrays, before worker use.

- FCFS/SJF/HRRN are multi-server versions: a worker keeps its assigned request
  until completion, selecting next request by arrival/size/response-ratio.
- RR rotates ready requests after a chunk or decode step.
- Phase priorities choose among ready, nonbusy jobs. They do not preempt jobs
  already in flight and may use both workers for the same phase.
- Balanced phases alternates preferred phase per dispatch, falling back when
  that phase has no eligible request.
- Fixed/count/feedback round policies can overlap a cycle's prefill with existing
  decoders; include a newly completed prefill in that cycle's decode work, then
  barrier before the next prefill cycle. Adaptive4 uses four decoder rounds.

These extend the serial policy families; two workers necessarily change
dispatch/ownership semantics and are not identical serial schedules.

## Evidence and validation

Record per-job start/end, request/cache exclusivity, worker/thread IDs, token IDs,
TTFT, final-output completion, TPOT, gaps, throughput and CPU wall/process time.
Map native stream worker IDs via before/after Mach thread snapshots around a
tiny stream warm-up. Sample their native CPU times every .1 seconds. Report
aggregate tracked-native CPU time divided by wall time and sample windows with
both active and combined CPU time >1.1 times elapsed wall time. Job interval
overlap alone is concurrency, not proof of native simultaneous CPU execution.
OS placement, internal library threads and sampled timing limit attribution.

Fake-model tests exercise all 24 modes, output equivalence, request exclusivity
and nonpreemptive ownership. Independently validate real outputs, work, timing
and sampling data after execution. Keep failed setup attempts separate from
measured runs. A first setup failed before timing with a CPU stream-ownership
error; a full main-thread forward warm-up materializes private lazy model state.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/cpu_thread_experiment.py
```
