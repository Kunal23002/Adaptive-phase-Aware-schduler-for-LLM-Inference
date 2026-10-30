"""Replay adaptive/fixed round queues independently of the model executor."""

from collections import deque
import csv
import json
from pathlib import Path
import sys


def validate(path):
    report = json.loads(path.read_text())
    assert len(report["runs"]) == 15
    assert len({(r["case"], r["trial"]) for r in report["runs"]}) == 15
    reference = [r["generated_tokens"] for r in report["runs"][0]["requests"]]
    for run in report["runs"]:
        policy, chunk, rounds = report["cases"][run["case"]]
        queue = list(range(5))
        pending = deque()
        remaining = report["prompt_token_counts"][:]
        generated = [0] * 5
        lengths = [len(row["generated_tokens"]) for row in run["requests"]]
        assert [r["generated_tokens"] for r in run["requests"]] == reference
        prior_end = 0
        for step in run["trace"]:
            prefill = [i for i in queue if remaining[i] > 0]
            decode = [i for i in queue if remaining[i] == 0]
            assert step["ready_prefill"] == [f"R{i+1}" for i in prefill]
            assert step["ready_decode"] == [f"R{i+1}" for i in decode]
            if pending:
                index = pending.popleft()
            elif prefill:
                index = prefill[0]
            else:
                pending.extend(decode * rounds)
                index = pending.popleft()
            assert step["request"] == f"R{index+1}"
            phase = "prefill" if remaining[index] else "decode"
            assert step["phase"] == phase
            queue.remove(index)
            if phase == "prefill":
                budget = chunk if policy == "fixed_rounds" else (
                    512 if len(decode) == 0 else 256 if len(decode) <= 2 else 128)
                assert step["prefill_budget"] == budget
                work = min(budget, remaining[index])
                assert step["input_tokens"] == work
                remaining[index] -= work
                generated[index] += remaining[index] == 0
            else:
                assert step["input_tokens"] == 1
                generated[index] += 1
            if generated[index] == lengths[index]:
                pending = deque(i for i in pending if i != index)
            else:
                queue.append(index)
            if phase == "prefill":
                pending.extend([i for i in queue if remaining[i] == 0] * rounds)
            assert prior_end <= step["started_s"] <= step["ended_s"] <= run["makespan_s"]
            prior_end = step["ended_s"]
        assert not queue and not pending and remaining == [0] * 5
        assert generated == lengths == [32] * 5
        assert sum(s["input_tokens"] for s in run["trace"] if s["phase"] == "prefill") == sum(report["prompt_token_counts"])
        assert sum(s["phase"] == "decode" for s in run["trace"]) == 155
        for row in run["requests"]:
            events = row["token_times_s"]
            assert len(events) == 32 and all(a <= b for a, b in zip(events, events[1:]))
            assert abs(row["ttft_s"] - events[0]) < 1e-9
            assert abs(row["tpot_s"] - (events[-1] - events[0])/31) < 1e-9
    with path.with_name("per_request_metrics.csv").open() as source:
        assert len(list(csv.DictReader(source))) == 75
    print("PASS: 15 runs, 75 outputs, budgets/rounds independently replayed, identical tokens, timing checks and CSV.")
    for name, metrics in report["summary"].items():
        print(name, {k: round(v["mean"], 5) for k, v in metrics.items()})
    for name in report["cases"]:
        run = next(r for r in report["runs"] if r["case"] == name)
        print(name, "prefill budgets", [s["prefill_budget"] for s in run["trace"] if s["phase"] == "prefill"])


if __name__ == "__main__":
    validate(Path(sys.argv[1]))
