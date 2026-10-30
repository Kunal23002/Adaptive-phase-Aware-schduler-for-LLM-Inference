"""Matched engine-level comparison: native continuous batching vs custom loop."""

import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
import random
import statistics
import time

from baseline_requests import ROOT
from fcfs_round_robin import execute
from five_prompt_workload import prompts


CASES = {
    "native2048": ("native", 2048, .5),
    "native128": ("native", 128, .5),
    "fcfs": ("fcfs", 128, .5),
    "round_robin": ("round_robin", 128, .5),
    "sjf": ("sjf", 128, .5),
    "hrrn": ("hrrn", 128, .5),
    "prefill_priority": ("prefill_priority", 128, .5),
    "decode_priority": ("decode_priority", 128, .5),
    "balanced_phases": ("balanced_phases", 128, .5),
    "fixed128": ("fixed_rounds", 128, .5),
    "count_adaptive": ("adaptive_rounds", 128, .5),
    "feedback500ms": ("feedback_rounds", 128, .5),
    "feedback1000ms": ("feedback_rounds", 128, 1.0),
}


def native_execute(model, tokenizer, inputs, chunk=2048, limit=32):
    import mlx.core as mx
    from mlx_lm.generate import BatchGenerator

    engine = BatchGenerator(model, max_tokens=limit,
                            stop_tokens=[[t] for t in sorted(tokenizer.eos_token_ids)],
                            prefill_step_size=chunk)
    uids = engine.insert(inputs, max_tokens=[limit]*len(inputs))
    rows = {uid: {"id":f"R{i+1}", "arrival_s":0.0, "prompt_tokens":len(inputs[i]),
                  "generated_tokens":[], "token_times_s":[], "finish_reason":None}
            for i, uid in enumerate(uids)}
    mx.synchronize(engine.stream)
    trace = []
    start = time.perf_counter()
    try:
        while any(row["finish_reason"] is None for row in rows.values()):
            begin = time.perf_counter()-start
            prompt_responses, responses = engine.next()
            # Tokens returned by the public API are already Python integers.
            # Do not add a sync that waits for native asynchronous lookahead.
            observed = time.perf_counter()-start
            trace.append({"started_s":begin, "ended_s":observed,
                          "prompt_response_count":len(prompt_responses),
                          "emissions":[{"id":rows[r.uid]["id"], "token":r.token,
                                        "finish_reason":r.finish_reason} for r in responses]})
            for response in responses:
                row = rows[response.uid]
                if row["finish_reason"] is not None:
                    raise RuntimeError("Emission after completion")
                row["generated_tokens"].append(int(response.token))
                row["token_times_s"].append(observed)
                if response.finish_reason is not None:
                    row["finish_reason"] = response.finish_reason
                    row["completed_s"] = observed
        elapsed = time.perf_counter()-start
    finally:
        drain = time.perf_counter()
        mx.synchronize(engine.stream)
        engine.close()
        cleanup = time.perf_counter()-drain
    for row in rows.values():
        row["text"] = tokenizer.decode(row["generated_tokens"])
        row["first_token_s"] = row["token_times_s"][0]
    return {"policy":"native", "requests":list(rows.values()), "trace":trace,
            "engine_elapsed_s":elapsed, "cleanup_s":cleanup,
            "native_settings":{"prefill_step_size":chunk, "prefill_batch_size":8,
                               "completion_batch_size":32, "prefix_reuse":False}}


def metrics(run):
    gaps = []
    for row in run["requests"]:
        events = row["token_times_s"]
        local_gaps = [b-a for a,b in zip(events,events[1:])]
        row.update(ttft_s=events[0]-row["arrival_s"],
                   output_completion_s=events[-1]-row["arrival_s"],
                   tpot_s=statistics.mean(local_gaps), max_token_gap_s=max(local_gaps))
        gaps.extend(local_gaps)
    keys = ("ttft_s","output_completion_s","tpot_s","max_token_gap_s")
    result = {k:statistics.mean(row[k] for row in run["requests"]) for k in keys}
    makespan = max(row["token_times_s"][-1] for row in run["requests"])
    result.update(makespan_s=makespan,
                  output_tokens_s=sum(len(row["generated_tokens"]) for row in run["requests"])/makespan,
                  worst_ttft_s=max(row["ttft_s"] for row in run["requests"]),
                  worst_gap_s=max(gaps), gap_over_500ms_fraction=sum(g>.5 for g in gaps)/len(gaps),
                  pooled_gap_p95_s=statistics.quantiles(gaps,n=100,method="inclusive")[94])
    run["metrics"] = result


def main():
    import mlx.core as mx
    from mlx_lm import load

    folder = ROOT/"results"/("native-comparison-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    folder.mkdir(parents=True, exist_ok=False)
    model, tokenizer = load(str(ROOT/"models/Llama-3.2-3B-Instruct-4bit"))
    workload = prompts()
    inputs = [tokenizer.encode(p) for p in workload]
    report = {"versions":{k:version(k) for k in ("mlx","mlx-lm")}, "device":str(mx.default_device()),
              "model_revision":json.loads((ROOT/"configs/baseline.json").read_text())["model_revision"],
              "prompts":workload, "prompt_token_counts":list(map(len,inputs)),
              "cases":CASES, "output_cap":32, "trials":3,
              "matching":"All five ready at time zero; identical pretokenized raw prompts (no chat template), greedy, EOS respected, fresh independent caches, no prefix reuse, same loaded weights and GPU. No HTTP. Load/tokenization/initial queue creation excluded.",
              "timing":"Native tokens observed when BatchGenerator.next returns; tokens in one response batch share a timestamp. Custom tokens observed at synchronized work-unit completion. Completion=last output token availability, makespan=last token across requests. Native lookahead/cleanup drain excluded and separately recorded.",
              "limitation":"Whole-executor comparison, not policy-only: native cross-request batching, padding, logprob work, lookahead and response granularity differ from synchronized unbatched custom model calls.",
              "runs":[]}
    # Small real-model feasibility/correctness check before the full workload.
    checks = [tokenizer.encode("Count from one to twenty:"),tokenizer.encode("List the months:")]
    reference = execute(model,tokenizer,checks,"fcfs",limit=8,available_timing=True)
    pilot = native_execute(model,tokenizer,checks,chunk=128,limit=8)
    report["pilot_tokens_match"] = [r["generated_tokens"] for r in reference["requests"]] == [r["generated_tokens"] for r in pilot["requests"]]
    report["pilot_completed"] = all(len(r["generated_tokens"])==8 for r in pilot["requests"])
    print("PILOT",json.dumps({"tokens_match":report["pilot_tokens_match"],"completed":report["pilot_completed"]}),flush=True)
    rng = random.Random(259)
    for trial in range(1,4):
        order = list(CASES)
        rng.shuffle(order)
        for name in order:
            policy, chunk, target = CASES[name]
            execute(model,tokenizer,[tokenizer.encode("Say hello.")],"fcfs",limit=4)
            mx.clear_cache()
            run = (native_execute(model,tokenizer,inputs,chunk=chunk) if policy=="native" else
                   execute(model,tokenizer,inputs,policy,chunk=chunk,target_gap_s=target,available_timing=True))
            run.update(case=name,trial=trial)
            metrics(run)
            report["runs"].append(run)
            (folder/"measurements.json").write_text(json.dumps(report,indent=2)+"\n")
            print(json.dumps({"case":name,"trial":trial,**run["metrics"]}),flush=True)
    expected = [row["generated_tokens"] for row in report["runs"][0]["requests"]]
    report["main_tokens_match"] = {name:all([row["generated_tokens"] for row in r["requests"]]==expected for r in report["runs"] if r["case"]==name) for name in CASES}
    report["summary"] = {name:{key:{"mean":statistics.mean(r["metrics"][key] for r in report["runs"] if r["case"]==name),
                                     "median":statistics.median(r["metrics"][key] for r in report["runs"] if r["case"]==name),
                                     "stdev":statistics.stdev(r["metrics"][key] for r in report["runs"] if r["case"]==name),
                                     "values":[r["metrics"][key] for r in report["runs"] if r["case"]==name]}
                              for key in report["runs"][0]["metrics"]} for name in CASES}
    (folder/"measurements.json").write_text(json.dumps(report,indent=2)+"\n")
    with (folder/"per_request_metrics.csv").open("w",newline="") as source:
        fields=["case","trial","id","ttft_s","output_completion_s","tpot_s","max_token_gap_s"]
        writer=csv.DictWriter(source,fieldnames=fields)
        writer.writeheader()
        for run in report["runs"]:
            for row in run["requests"]:
                writer.writerow({k:run[k] if k in ("case","trial") else row[k] for k in fields})
    print("RESULTS",folder,flush=True)
    print("OUTPUT_MATCHES",json.dumps(report["main_tokens_match"]),flush=True)
    for name,stats in report["summary"].items():
        print(name,json.dumps({k:round(v["mean"],4) for k,v in stats.items()}),flush=True)


if __name__ == "__main__":
    main()
