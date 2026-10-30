"""Independently replay phase-policy queues and check saved measurements."""

from collections import deque
import csv
import json
from pathlib import Path
import sys


def validate(path):
    report = json.loads(path.read_text())
    assert len(report["runs"]) == 12
    assert len({(r["policy"], r["trial"]) for r in report["runs"]}) == 12
    reference = [r["generated_tokens"] for r in report["runs"][0]["requests"]]
    for run in report["runs"]:
        queue = deque(range(5))
        remaining = report["prompt_token_counts"][:]
        counts = [0] * 5
        phases = ["prefill"] * 5
        preferred = "prefill"
        assert [r["generated_tokens"] for r in run["requests"]] == reference
        for step in run["trace"]:
            ready = {p: [f"R{i+1}" for i in queue if phases[i] == p]
                     for p in ("prefill", "decode")}
            assert ready["prefill"] == step["ready_prefill"]
            assert ready["decode"] == step["ready_decode"]
            policy = run["policy"]
            if policy != "round_robin":
                phase = ("prefill" if policy == "prefill_priority" else
                         "decode" if policy == "decode_priority" else preferred)
                if not ready[phase]:
                    phase = "decode" if phase == "prefill" else "prefill"
                index = next(i for i in queue if phases[i] == phase)
                queue.remove(index)
                queue.appendleft(index)
                preferred = "decode" if phase == "prefill" else "prefill"
            index = queue[0]
            assert step["request"] == f"R{index+1}"
            assert step["phase"] == phases[index]
            if phases[index] == "prefill":
                work = min(report["chunk"], remaining[index])
                assert step["input_tokens"] == work
                remaining[index] -= work
                if remaining[index] == 0:
                    phases[index] = "decode"
                    counts[index] += 1
            else:
                assert step["input_tokens"] == 1
                counts[index] += 1
            if counts[index] == len(run["requests"][index]["generated_tokens"]):
                queue.popleft()
            else:
                queue.rotate(-1)
            assert step["started_s"] <= step["ended_s"] <= run["makespan_s"]
        assert not queue
        assert counts == [32] * 5
        assert len(run["trace"]) == 169
        for row in run["requests"]:
            events = row["token_times_s"]
            assert len(events) == 32
            assert all(a <= b for a, b in zip(events, events[1:]))
            assert abs(row["ttft_s"] - events[0]) < 1e-9
            assert abs(row["tpot_s"] - (events[-1] - events[0]) / 31) < 1e-9
    with path.with_name("per_request_metrics.csv").open() as source:
        assert len(list(csv.DictReader(source))) == 60
    print("PASS: 12 runs, 60 responses, identical outputs, independently replayed queues and phases, timing formulas, CSV.")
    for policy, metrics in report["summary"].items():
        print(policy, {k: round(v["mean"], 4) for k, v in metrics.items()})


if __name__ == "__main__":
    validate(Path(sys.argv[1]))
