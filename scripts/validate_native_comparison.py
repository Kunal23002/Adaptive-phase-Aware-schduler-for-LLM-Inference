"""Validate matched native/custom observations independently of runner metrics."""

import csv
import json
from pathlib import Path
import statistics
import sys


def near(a,b):
    assert abs(a-b)<1e-8, (a,b)


def validate(path):
    report=json.loads(path.read_text())
    assert len(report["runs"])==39
    assert len({(r["case"],r["trial"]) for r in report["runs"]})==39
    assert report["prompt_token_counts"]==[860,17,370,18,221]
    reference=None
    matches={}
    for run in report["runs"]:
        assert [r["id"] for r in run["requests"]]==[f"R{i}" for i in range(1,6)]
        assert [r["prompt_tokens"] for r in run["requests"]]==report["prompt_token_counts"]
        tokens=[r["generated_tokens"] for r in run["requests"]]
        if reference is None:
            reference=tokens
        matches.setdefault(run["case"],[]).append(tokens==reference)
        gaps=[]
        for row in run["requests"]:
            events=row["token_times_s"]
            assert row["arrival_s"]==0 and len(events)==len(row["generated_tokens"])==32
            assert row["finish_reason"]=="length"
            assert all(a<=b for a,b in zip(events,events[1:]))
            near(row["ttft_s"],events[0])
            near(row["output_completion_s"],events[-1])
            near(row["tpot_s"],(events[-1]-events[0])/31)
            near(row["max_token_gap_s"],max(b-a for a,b in zip(events,events[1:])))
            gaps.extend(b-a for a,b in zip(events,events[1:]))
        for key in ("ttft_s","output_completion_s","tpot_s","max_token_gap_s"):
            near(run["metrics"][key],statistics.mean(r[key] for r in run["requests"]))
        makespan=max(r["token_times_s"][-1] for r in run["requests"])
        near(run["metrics"]["makespan_s"],makespan)
        near(run["metrics"]["output_tokens_s"],160/makespan)
        near(run["metrics"]["gap_over_500ms_fraction"],sum(g>.5 for g in gaps)/155)
        near(run["metrics"]["pooled_gap_p95_s"],statistics.quantiles(gaps,n=100,method="inclusive")[94])
        near(run["metrics"]["worst_gap_s"],max(gaps))
        observed={r["id"]:[] for r in run["requests"]}
        observed_times={r["id"]:[] for r in run["requests"]}
        prior_end=0
        progress={r["id"]:0 for r in run["requests"]}
        prompt_sizes={r["id"]:r["prompt_tokens"] for r in run["requests"]}
        for step in run["trace"]:
            assert prior_end<=step["started_s"]<=step["ended_s"]
            prior_end=step["ended_s"]
            if run["policy"]=="native":
                for emission in step["emissions"]:
                    rid=emission["id"]
                    observed[rid].append(emission["token"])
                    observed_times[rid].append(step["ended_s"])
                    if emission["finish_reason"]:
                        assert emission["finish_reason"]=="length" and len(observed[rid])==32
            else:
                rid=step["request"]
                if step["phase"]=="prefill":
                    assert step["input_tokens"]<=step["prefill_budget"]
                    progress[rid]+=step["input_tokens"]
                    assert progress[rid]<=prompt_sizes[rid]
                else:
                    assert progress[rid]==prompt_sizes[rid] and step["input_tokens"]==1
                if step["phase"]=="decode" or progress[rid]==prompt_sizes[rid]:
                    observed_times[rid].append(step["ended_s"])
        for row in run["requests"]:
            assert observed_times[row["id"]]==row["token_times_s"]
            if run["policy"]=="native":
                assert observed[row["id"]]==row["generated_tokens"]
            else:
                assert progress[row["id"]]==row["prompt_tokens"]
        if run["policy"]!="native":
            assert sum(s["phase"]=="decode" for s in run["trace"])==155
    assert {k:all(v) for k,v in matches.items()}==report["main_tokens_match"]
    for name,stats in report["summary"].items():
        for key,values in stats.items():
            actual=[r["metrics"][key] for r in report["runs"] if r["case"]==name]
            assert len(actual)==3 and actual==values["values"]
            near(values["mean"],statistics.mean(actual))
            near(values["stdev"],statistics.stdev(actual))
    with path.with_name("per_request_metrics.csv").open() as source:
        assert len(list(csv.DictReader(source)))==195
    print("PASS: 39 runs, 195 responses, common metrics, availability traces, work conservation, summary statistics and CSV.")
    print("OUTPUT_MATCHES",report["main_tokens_match"])
    for name,stats in report["summary"].items():
        print(name,{k:round(v["mean"],5) for k,v in stats.items()})


if __name__=="__main__":
    validate(Path(sys.argv[1]))
