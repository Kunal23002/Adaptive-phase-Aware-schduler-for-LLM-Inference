# Experiment 7: balancing first-token delay and output gaps with feedback

User objective: reasonably smooth output while minimizing how long waiting
requests take to start responding. This is a heuristic targeting that trade-off,
not a mathematical proof of minimum latency or a hard real-time guarantee.

The feedback controller chooses the largest prefill budget from 32/64/128/256/512
whose predicted duration fits the remaining gap allowance after accounting for
the oldest decoder's token age and a whole serial decoder round. Multiply cost
estimates by safety factor 1.2. Estimate prefill seconds/input-token and decode
seconds/step using EWMA alpha .25 over completed synchronized work units.
Initial priors are .0035 and .05 seconds respectively, reset for every run.
Use no future measurements. With no decoder, choose 128 to discover short
waiting requests promptly. When no budget fits, choose 32 anyway to preserve
prefill progress; record infeasibility instead of claiming target compliance.

One prefill turn is followed by one token-generation step for each ready
decoder, including a newly completed prefill. Requests rotate within phase;
no CPU-per-request placement, cross-request batching or kernel preemption.

Compare fixed128, previous count-based adaptive, feedback500ms and feedback1000ms.
Targets are explicit experimental preferences, not externally validated user
perception thresholds. All controls freshly measured; same five prompts ready
at zero, 32-token cap, existing local model, three shuffled trial blocks, common
warm-up/cache reset. No new downloads. New arrivals are still out of scope.

Collect existing TTFT, completion, TPOT, gaps and throughput. Add fraction of
inter-token gaps exceeding .5/1 seconds, worst gap, and within-run empirical
pooled p95 across 155 intervals. This p95 is descriptive, correlated-token
data, not production tail-latency evidence or an independent-sample estimate.
First-token delay is measured separately, not counted as an inter-token gap.

Independent replay must verify all budgets, historical EWMA estimates,
decoder-round queue order, token equality, timing and gap metrics. Keep all
trials and report variability. Controller changes cold-start behavior as well
as timing feedback, so a difference from count-adaptive alone is not an
ablation proving that EWMA feedback caused the improvement.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/feedback_comparison.py
```
