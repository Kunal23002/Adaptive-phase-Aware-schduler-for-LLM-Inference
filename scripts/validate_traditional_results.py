"""Validate original four-policy traces and aggregates without an MLX runtime."""

from collections import Counter
import csv
import json
import math
from pathlib import Path
import statistics
import sys


def near(a, b):
    if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9):
        raise AssertionError((a, b))


def validate(path):
    report = json.loads(path.read_text())
    runs = report["runs"]
    policies = {"fcfs", "round_robin", "sjf", "hrrn"}
    assert len(runs) == 12
    assert {(r["policy"], r["trial"]) for r in runs} == {
        (policy, trial) for policy in policies for trial in (1, 2, 3)}
    reference = None
    for run in runs:
        assert len(run["requests"]) == 5
        assert Counter(s["phase"] for s in run["trace"]) == {"prefill": 14, "decode": 155}
        assert sum(s["input_tokens"] for s in run["trace"] if s["phase"] == "prefill") == 1486
        sequences = [row["generated_tokens"] for row in run["requests"]]
        if reference is None:
            reference = sequences
        assert sequences == reference
        for row in run["requests"]:
            times = row["token_times_s"]
            assert len(times) == len(row["generated_tokens"]) == 32
            assert row["finish_reason"] == "length" and row["arrival_s"] == 0
            assert all(a <= b for a, b in zip(times, times[1:]))
            near(row["ttft_s"], times[0])
            near(row["end_to_end_s"], row["completed_s"])
            near(row["tpot_s"], (times[-1] - times[0]) / 31)
            near(row["max_token_gap_s"], max(b - a for a, b in zip(times, times[1:])))
        for key in ("ttft_s", "end_to_end_s", "tpot_s", "max_token_gap_s"):
            near(run["metrics"][key], statistics.mean(r[key] for r in run["requests"]))
        near(run["output_tokens_s"], 160 / run["makespan_s"])
        prior = 0
        for step in run["trace"]:
            assert prior <= step["started_s"] <= step["ended_s"] <= run["makespan_s"]
            prior = step["ended_s"]
    for policy, summary in report["summary"].items():
        for key, stats in summary.items():
            values = [r["metrics"][key] for r in runs if r["policy"] == policy]
            near(stats["mean"], statistics.mean(values))
            near(stats["stdev"], statistics.stdev(values))
    with path.with_name("per_request_metrics.csv").open() as source:
        assert len(list(csv.DictReader(source))) == 60
    print("PASS: 12 traditional-policy runs, 60 responses, work counts, identical outputs, timing formulas and summaries.")


if __name__ == "__main__":
    validate(Path(sys.argv[1]))
