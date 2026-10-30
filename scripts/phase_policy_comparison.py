"""Explicit phase priorities versus a freshly measured Round Robin reference."""

import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
import random
import statistics

from baseline_requests import ROOT
from fcfs_round_robin import execute
from five_prompt_workload import prompts
from traditional_policy_metrics import add_metrics


POLICIES = ["round_robin", "prefill_priority", "decode_priority", "balanced_phases"]


def validate_trace(run):
    expected_next = "prefill"
    for step in run["trace"]:
        policy = run["policy"]
        if policy == "prefill_priority":
            expected = "prefill" if step["ready_prefill"] else "decode"
        elif policy == "decode_priority":
            expected = "decode" if step["ready_decode"] else "prefill"
        elif policy == "balanced_phases":
            expected = expected_next if step["ready_" + expected_next] else (
                "decode" if expected_next == "prefill" else "prefill")
        else:
            continue
        if step["phase"] != expected:
            raise RuntimeError(f"Phase selection violation: {step}")
        if step["request"] != step["ready_" + expected][0]:
            raise RuntimeError("Within-phase queue ordering violation")
        expected_next = "decode" if expected == "prefill" else "prefill"


def main():
    import mlx.core as mx
    from mlx_lm import load

    folder = ROOT/"results"/("phase-policies-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    folder.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT/"configs/baseline.json").read_text())
    model, tokenizer = load(str(ROOT/"models/Llama-3.2-3B-Instruct-4bit"))
    workload = prompts()
    inputs = [tokenizer.encode(p) for p in workload]
    report = {"versions":{k:version(k) for k in ("mlx-lm","mlx")},
              "model_revision":config["model_revision"], "prompts":workload,
              "prompt_token_counts":[len(p) for p in inputs], "chunk":128,"output_cap":32,
              "arrival":"Five requests ready at zero, input-order ties",
              "definitions":{
                  "prefill_priority":"Any prefill before decode; RR among requests in selected phase",
                  "decode_priority":"Any decode before prefill; RR among requests in selected phase",
                  "balanced_phases":"Alternate one prefill chunk and one decode step if both ready; serve available phase otherwise; RR within phase",
                  "round_robin":"One atomic work unit per request then rotate; no explicit phase preference"},
              "execution":"Unbatched common executor; synchronized operations; independent caches; greedy; first generated token sampled at final prefill. No HTTP or adaptive budgets.",
              "runs":[]}
    checks = [tokenizer.encode("Count from one to twenty:"),tokenizer.encode("List the months:")]
    reference = execute(model,tokenizer,checks,"fcfs",chunk=8,limit=8)
    expected = [row["generated_tokens"] for row in reference["requests"]]
    report["correctness_checks"] = {}
    for policy in POLICIES:
        run = execute(model,tokenizer,checks,policy,chunk=8,limit=8)
        validate_trace(run)
        matches = expected == [row["generated_tokens"] for row in run["requests"]]
        if not matches:
            raise RuntimeError(f"Correctness check failed: {policy}")
        report["correctness_checks"][policy] = matches
    rng = random.Random(259)
    for trial in range(1,4):
        order = POLICIES[:]
        rng.shuffle(order)
        for policy in order:
            execute(model,tokenizer,[tokenizer.encode("Say hello.")],"fcfs",limit=4)
            mx.clear_cache()
            run = execute(model,tokenizer,inputs,policy)
            validate_trace(run)
            run["trial"] = trial
            add_metrics(run)
            report["runs"].append(run)
            (folder/"measurements.json").write_text(json.dumps(report,indent=2)+"\n")
            print(json.dumps({"policy":policy,"trial":trial,**run["metrics"]}),flush=True)
    report["summary"] = {policy:{key:{"mean":statistics.mean(r["metrics"][key] for r in report["runs"] if r["policy"]==policy),
                                      "stdev":statistics.stdev(r["metrics"][key] for r in report["runs"] if r["policy"]==policy),
                                      "values":[r["metrics"][key] for r in report["runs"] if r["policy"]==policy]}
                                  for key in report["runs"][0]["metrics"]} for policy in POLICIES}
    (folder/"measurements.json").write_text(json.dumps(report,indent=2)+"\n")
    with (folder/"per_request_metrics.csv").open("w",newline="") as output:
        fields=["policy","trial","id","ttft_s","end_to_end_s","tpot_s","executor_wait_s","max_token_gap_s"]
        writer=csv.DictWriter(output,fieldnames=fields);writer.writeheader()
        for run in report["runs"]:
            for row in run["requests"]:
                writer.writerow({**{k:row[k] for k in fields if k not in ("policy","trial")},"policy":run["policy"],"trial":run["trial"]})
    print("RESULTS",folder,flush=True)
    for policy, metrics in report["summary"].items():
        print(policy,json.dumps({k:round(v["mean"],4) for k,v in metrics.items()}),flush=True)


if __name__ == "__main__":
    main()
