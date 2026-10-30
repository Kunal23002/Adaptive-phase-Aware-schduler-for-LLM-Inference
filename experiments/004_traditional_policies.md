# Experiment 4: traditional scheduling policies and metrics

Add nonpreemptive Shortest Job First (SJF) and Highest Response Ratio Next
(HRRN) to the existing FCFS/Round Robin comparison. Fresh measurements of all
four policies, five fixed prompts, three repeats each. Workload generator:
`scripts/five_prompt_workload.py`. Prompt token counts: 860/17/370/18/221.

The same common direct-call executor processes at most 128 prompt tokens or
one decode step per atomic operation. No cross-request batching or HTTP. The
five requests are ready at time zero; each has a 32-token output cap, greedy
sampling, independent caches, and EOS handling. Same model/revision as before.
Per-run caches reset and a common tiny warm-up precedes timing. Model stays
loaded. Policy order shuffled within each three-trial block with seed 259
(only ordering, not inference sampling).

## Policy definitions

- FCFS: nonpreemptive, R1..R5.
- RR: rotate after each atomic operation, equal work-unit quantum, not equal time.
- SJF: nonpreemptive, shortest estimated job first. Prompt token count plus
  the common output allowance is a proportional service-size proxy. With equal
  output limits this ranks by prompt length; it is not a known actual runtime
  or future output-length oracle.
- HRRN: nonpreemptive, select the highest `1 + waiting / estimated service`
  score. Use the same proportional size proxy and break ties by input order.
  At the first dispatch all scores are exactly 1, so R1 starts. Thereafter all
  unstarted requests have equal waits, making the order shortest-proxy first.
  Converting the proxy to seconds by any common positive scale leaves every
  selection unchanged in this simultaneous-arrival workload. Absolute scores
  are not calibrated runtime predictions. A shortest-size initial tie-break
  instead would make HRRN match SJF here; report the tie-break explicitly.

This experiment cannot demonstrate HRRN's aging advantage under new arrivals.
SRTF would also add little differentiation from SJF with no later arrivals and
monotonically decreasing estimated remaining work. Staggered arrivals are a
separate future experiment; do not fabricate additional distinctions here.

## Metrics

See `docs/METRICS.md`: TTFT, end-to-end/turnaround latency, TPOT, first-dispatch
delay, residual executor waiting, maximum output gap, makespan, output throughput,
and worst TTFT among five. Store per-request data and a CSV, then aggregate per
trial and over the three trial means. Preserve standard deviation/range.

## Source grounding

- [OSTEP scheduling introduction](https://pages.cs.wisc.edu/~remzi/OSTEP/cpu-sched.pdf):
  FCFS, SJF, preemption, RR, turnaround and scheduler response metrics.
- [Waterloo CS350 scheduling notes](https://student.cs.uwaterloo.ca/~cs350/W07/notes/fullnotes.pdf):
  HRRN score using wait and estimated service, nonpreemptive selection. Our
  arrival-order tie-break differs from the notes' shortest-burst tie-break.
- [Illinois scheduling coursebook](https://cs341.cs.illinois.edu/coursebook/Scheduling):
  SJF, priority and scheduling efficiency measures.

Other traditional candidates include SRTF, static priority, and MLFQ. Priority
requires a meaningful external priority assignment; MLFQ needs explicit queue,
allotment and boost rules. They are not measured in this four-policy pilot.
[OSTEP MLFQ](https://pages.cs.wisc.edu/~remzi/OSTEP/cpu-sched-mlfq.pdf) provides
the reference for a possible later MLFQ implementation.

## Execution

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/traditional_policy_metrics.py
```

Uses host Metal access; no downloads. Results, work-unit traces, all tokens and
metrics CSV are written under an ignored `results/traditional-policies-*` folder.
