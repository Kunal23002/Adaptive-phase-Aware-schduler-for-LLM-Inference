"""Validate isolated CPU-thread screening data and native CPU-time evidence."""

import csv
import json
from pathlib import Path
import statistics
import sys


def near(a,b):
    assert abs(a-b)<1e-7,(a,b)


def native_ratio(run):
    observation=run["native_cpu_sampling"]
    tids=observation["mapped_tids"]
    samples=observation["samples"]
    if not samples or any(t is None for t in tids):
        return None
    first,last=samples[0],samples[-1]
    dt=last["at_s"]-first["at_s"]
    if dt<=0 or any(first["cpu_s"].get(str(t)) is None or last["cpu_s"].get(str(t)) is None for t in tids):
        return None
    return sum(last["cpu_s"][str(t)]-first["cpu_s"][str(t)] for t in tids)/dt


def cross_phase_native_windows(run):
    """CPU-time excess in windows entirely within two different-phase jobs."""
    if run["worker_count"]!=2:
        return 0
    tids=run["native_cpu_sampling"]["mapped_tids"]
    if any(t is None for t in tids):
        return 0
    count=0
    samples=run["native_cpu_sampling"]["samples"]
    for a,b in zip(samples,samples[1:]):
        dt=b["at_s"]-a["at_s"]
        if dt<.05:
            continue
        units=[next((s for s in run["trace"] if s["worker"]==w and
                     s["started_s"]+.002<=a["at_s"] and s["ended_s"]-.002>=b["at_s"]),None)
               for w in (0,1)]
        if any(s is None for s in units) or units[0]["phase"]==units[1]["phase"]:
            continue
        before=[a["cpu_s"].get(str(t)) for t in tids]
        after=[b["cpu_s"].get(str(t)) for t in tids]
        if any(v is None for v in before+after):
            continue
        deltas=[end-start for start,end in zip(before,after)]
        if min(deltas)>.001 and sum(deltas)>1.1*dt:
            count+=1
    return count


def validate(path):
    report=json.loads(path.read_text())
    assert report["device"]=="Device(cpu, 0)"
    assert len(report["runs"])==24
    assert len({(r["case"],r["worker_count"]) for r in report["runs"]})==24
    reference=[r["generated_tokens"] for r in report["runs"][0]["requests"]]
    for run in report["runs"]:
        assert len(run["requests"])==5
        assert [r["prompt_tokens"] for r in run["requests"]]==report["prompt_token_counts"]
        assert [r["generated_tokens"] for r in run["requests"]]==reference
        assert run["native_cpu_sampling"]["error"] is None
        worker_counts=set()
        steps=run["trace"]
        for row in run["requests"]:
            units=sorted((s for s in steps if s["request"]==row["id"]),key=lambda s:s["started_s"])
            assert all(a["ended_s"]<=b["started_s"] for a,b in zip(units,units[1:]))
            offset=0; tokens=[]; times=[]
            for unit in units:
                worker_counts.add(unit["worker"])
                assert unit["started_s"]<=unit["ended_s"]<=run["wall_s"]
                if unit["phase"]=="prefill":
                    assert unit["input_tokens"]==min(unit["budget"],row["prompt_tokens"]-offset)
                    offset+=unit["input_tokens"]
                else:
                    assert offset==row["prompt_tokens"] and unit["input_tokens"]==1
                assert unit["offset_after"]==offset
                if unit["token"] is not None:
                    tokens.append(unit["token"]); times.append(unit["ended_s"])
            assert offset==row["prompt_tokens"] and tokens==row["generated_tokens"]
            assert times==row["token_times_s"] and len(tokens)==4
            assert row["finish_reason"]=="length"
            near(row["ttft_s"],times[0])
            near(row["output_completion_s"],times[-1])
            near(row["tpot_s"],(times[-1]-times[0])/3)
            if run["policy"] in ("fcfs","sjf","hrrn"):
                assert len({s["worker"] for s in units})==1
        assert worker_counts<=set(range(run["worker_count"]))
        for worker in worker_counts:
            units=sorted((s for s in steps if s["worker"]==worker),key=lambda s:s["started_s"])
            assert all(a["ended_s"]<=b["started_s"] for a,b in zip(units,units[1:]))
            assert len({s["python_tid"] for s in units})==1
            assert len({s["stream_native_tid"] for s in units})==1
        for key in ("ttft_s","output_completion_s","tpot_s","max_token_gap_s"):
            near(run["metrics"][key],statistics.mean(row[key] for row in run["requests"]))
        makespan=max(row["token_times_s"][-1] for row in run["requests"])
        near(run["metrics"]["makespan_s"],makespan)
        near(run["metrics"]["output_tokens_s"],20/makespan)
        if run["worker_count"]==1:
            near(run["cross_phase_job_overlap_s"],0)
    assert all(row["match"] for row in report["output_matches"])
    with path.with_name("per_request_metrics.csv").open() as source:
        assert len(list(csv.DictReader(source)))==120
    print("PASS: 24 runs, 120 matching four-token responses; private-cache and worker exclusivity, prompt/decode work, metrics and CSV verified.")
    print("PROMPT_TOKENS",report["prompt_token_counts"])
    for name in report["cases"]:
        runs={r["worker_count"]:r for r in report["runs"] if r["case"]==name}
        one,two=runs[1],runs[2]
        print(name,json.dumps({"one_ttft":one["metrics"]["ttft_s"],"two_ttft":two["metrics"]["ttft_s"],
                               "one_makespan":one["metrics"]["makespan_s"],"two_makespan":two["metrics"]["makespan_s"],
                               "speedup":one["metrics"]["makespan_s"]/two["metrics"]["makespan_s"],
                               "two_tpot":two["metrics"]["tpot_s"],"two_maxgap":two["metrics"]["worst_gap_s"],
                               "cross_phase_overlap_s":two["cross_phase_job_overlap_s"],
                               "native_cpu_per_wall":native_ratio(two),
                               "cross_phase_native_parallel_windows":cross_phase_native_windows(two),
                               "parallel_cpu_intervals":two["native_cpu_sampling"]["parallel_cpu_intervals"]}))


if __name__=="__main__":
    validate(Path(sys.argv[1]))
