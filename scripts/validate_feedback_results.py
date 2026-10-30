"""Independent replay of feedback budgets, round queues, EWMA and metrics."""

from collections import deque
import csv
import json
from pathlib import Path
import statistics
import sys


def near(a, b):
    assert abs(a-b) < 1e-8, (a, b)


def validate(path):
    report = json.loads(path.read_text())
    assert len(report["runs"]) == 12
    assert len({(r["case"], r["trial"]) for r in report["runs"]}) == 12
    reference = [r["generated_tokens"] for r in report["runs"][0]["requests"]]
    budgets = {}
    for run in report["runs"]:
        policy, target = report["cases"][run["case"]]
        queue = list(range(5))
        pending = deque()
        remaining = report["prompt_token_counts"][:]
        generated = [0] * 5
        prefill_cost, decode_cost = 0.0035, 0.05
        prior_end = 0.0
        assert [r["generated_tokens"] for r in run["requests"]] == reference
        for step in run["trace"]:
            prefill = [i for i in queue if remaining[i]]
            decode = [i for i in queue if not remaining[i]]
            assert step["ready_prefill"] == [f"R{i+1}" for i in prefill]
            assert step["ready_decode"] == [f"R{i+1}" for i in decode]
            if pending:
                index = pending.popleft()
            elif prefill:
                index = prefill[0]
            else:
                pending.extend(decode)
                index = pending.popleft()
            assert step["request"] == f"R{index+1}"
            phase = "prefill" if remaining[index] else "decode"
            assert step["phase"] == phase
            if phase == "prefill":
                if policy == "fixed_rounds":
                    budget = 128
                elif policy == "adaptive_rounds":
                    budget = 512 if not decode else 256 if len(decode) <= 2 else 128
                else:
                    decision = step["feedback"]
                    now = decision["at_s"]
                    assert prior_end <= now <= step["started_s"]
                    age = max((now-run["requests"][i]["token_times_s"][generated[i]-1] for i in decode), default=0)
                    reserve = 1.2*len(decode)*decode_cost
                    room = target-age-reserve
                    fitting = [c for c in (32,64,128,256,512) if 1.2*c*prefill_cost <= room]
                    budget = (max(fitting) if fitting else 32) if decode else 128
                    assert decision["decoder_count"] == len(decode)
                    assert decision["fits_target"] == (bool(fitting) if decode else None)
                    for a,b in ((decision["oldest_age_s"],age),
                                (decision["decode_reserve_s"],reserve),
                                (decision["headroom_s"],room),
                                (decision["estimated_prefill_s_per_token"],prefill_cost),
                                (decision["estimated_decode_step_s"],decode_cost),
                                (decision["target_gap_s"],target),
                                (decision["predicted_bound_s"],age+reserve+1.2*budget*prefill_cost)):
                        near(a,b)
                assert step["prefill_budget"] == budget
                work = min(remaining[index],budget)
                assert step["input_tokens"] == work
                remaining[index] -= work
                generated[index] += remaining[index] == 0
            else:
                assert step["input_tokens"] == 1
                assert step["feedback"] is None
                generated[index] += 1
            duration = step["ended_s"] - step["started_s"]
            if phase == "prefill":
                prefill_cost = .75*prefill_cost + .25*duration/step["input_tokens"]
            else:
                decode_cost = .75*decode_cost + .25*duration
            queue.remove(index)
            if generated[index] < 32:
                queue.append(index)
            if phase == "prefill":
                pending.extend(i for i in queue if not remaining[i])
            assert prior_end <= step["started_s"] <= step["ended_s"] <= run["makespan_s"]
            prior_end = step["ended_s"]
        assert not queue and not pending and remaining == [0]*5 and generated == [32]*5
        assert sum(s["input_tokens"] for s in run["trace"] if s["phase"] == "prefill") == sum(report["prompt_token_counts"])
        assert sum(s["phase"] == "decode" for s in run["trace"]) == 155
        gaps = []
        for row in run["requests"]:
            events = row["token_times_s"]
            assert len(events) == 32
            assert all(a <= b for a,b in zip(events,events[1:]))
            near(row["ttft_s"],events[0])
            near(row["tpot_s"],(events[-1]-events[0])/31)
            gaps.extend(b-a for a,b in zip(events,events[1:]))
        near(run["metrics"]["gap_over_500ms_fraction"],sum(g>.5 for g in gaps)/len(gaps))
        near(run["metrics"]["gap_over_1000ms_fraction"],sum(g>1 for g in gaps)/len(gaps))
        near(run["metrics"]["pooled_gap_p95_s"],statistics.quantiles(gaps,n=100,method="inclusive")[94])
        near(run["metrics"]["worst_gap_s"],max(gaps))
        budgets.setdefault(run["case"],[]).append([s["prefill_budget"] for s in run["trace"] if s["phase"]=="prefill"])
    with path.with_name("per_request_metrics.csv").open() as source:
        assert len(list(csv.DictReader(source))) == 60
    print("PASS: 12 runs, 60 matching responses, independent budget/EWMA/queue replay, gap metrics and CSV.")
    print("DEVICE", report["device"])
    for name, metrics in report["summary"].items():
        print(name, {k: round(v["mean"],5) for k,v in metrics.items()})
        print("BUDGETS",name,budgets[name])


if __name__ == "__main__":
    validate(Path(sys.argv[1]))
