"""Four traditional policy baselines plus explicit presentation metrics."""

import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
import random
import statistics

from baseline_requests import ROOT
from fcfs_round_robin import execute
from five_prompt_workload import prompts as fixed_prompts


def add_metrics(run):
    for row in run["requests"]:
        units = [s for s in run["trace"] if s["request"] == row["id"]]
        service = sum(s["ended_s"] - s["started_s"] for s in units)
        row["ttft_s"] = row["first_token_s"] - row["arrival_s"]
        row["end_to_end_s"] = row["completed_s"] - row["arrival_s"]
        row["first_dispatch_delay_s"] = units[0]["started_s"] - row["arrival_s"]
        row["measured_service_s"] = service
        row["executor_wait_s"] = max(0.0, row["end_to_end_s"] - service)
        times = row["token_times_s"]
        row["tpot_s"] = (times[-1]-times[0])/(len(times)-1) if len(times)>1 else None
    run["metrics"] = {key:statistics.mean(row[key] for row in run["requests"])
                      for key in ("ttft_s", "end_to_end_s", "first_dispatch_delay_s", "executor_wait_s", "tpot_s", "max_token_gap_s")}
    run["metrics"].update(makespan_s=run["makespan_s"], output_tokens_s=run["output_tokens_s"],
                          worst_ttft_s=max(row["ttft_s"] for row in run["requests"]))


def main():
    import mlx.core as mx
    from mlx_lm import load

    config = json.loads((ROOT/"configs/baseline.json").read_text())
    prompts = fixed_prompts()
    folder = ROOT/"results"/("traditional-policies-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    folder.mkdir(parents=True, exist_ok=False)
    model, tokenizer = load(str(ROOT/"models/Llama-3.2-3B-Instruct-4bit"))
    inputs = [tokenizer.encode(p) for p in prompts]
    report = {"versions":{k:version(k) for k in ("mlx-lm","mlx")},
              "prompts":prompts, "prompt_tokens":[len(p) for p in inputs],
              "model_revision":config["model_revision"], "chunk":128, "output_cap":32,
              "arrival":"All five ready at zero; tie order R1..R5",
              "size_estimate":"prompt token count + common output cap 32; proxy units, not seconds or known actual output length",
              "hrrn":"Nonpreemptive; maximize 1 + waiting/proxy_service; first dispatch ratios all exactly 1, tie by arrival order. After first job, equal waiting times imply shortest proxy among the rest. This batch does not test aging against new arrivals.",
              "execution":"Same unbatched direct-call executor, independent caches, greedy, synchronized work units, no HTTP or custom phase priorities.",
              "runs":[]}
    rng = random.Random(259)
    for trial in range(1,4):
        policies = ["fcfs","round_robin","sjf","hrrn"]
        rng.shuffle(policies)
        for policy in policies:
            execute(model,tokenizer,[tokenizer.encode("Say hello.")],"fcfs",limit=4)
            mx.clear_cache()
            run = execute(model,tokenizer,inputs,policy)
            run["trial"] = trial
            add_metrics(run)
            report["runs"].append(run)
            (folder/"measurements.json").write_text(json.dumps(report,indent=2)+"\n")
            print(json.dumps({"policy":policy,"trial":trial,**run["metrics"]}),flush=True)
    report["summary"] = {}
    for policy in ("fcfs","round_robin","sjf","hrrn"):
        runs = [r for r in report["runs"] if r["policy"]==policy]
        report["summary"][policy] = {key:{"mean":statistics.mean(r["metrics"][key] for r in runs),
                                            "stdev":statistics.stdev(r["metrics"][key] for r in runs),
                                            "min":min(r["metrics"][key] for r in runs),
                                            "max":max(r["metrics"][key] for r in runs)} for key in runs[0]["metrics"]}
    (folder/"measurements.json").write_text(json.dumps(report,indent=2)+"\n")
    with (folder/"per_request_metrics.csv").open("w",newline="") as output:
        fields=["policy","trial","id","prompt_tokens","ttft_s","end_to_end_s","executor_wait_s","first_dispatch_delay_s","tpot_s","max_token_gap_s"]
        writer=csv.DictWriter(output,fieldnames=fields); writer.writeheader()
        for run in report["runs"]:
            for row in run["requests"]:
                writer.writerow({**{k:row[k] for k in fields if k not in ("policy","trial")},"policy":run["policy"],"trial":run["trial"]})
    print("RESULTS",folder,flush=True)
    for policy,values in report["summary"].items():
        print(policy,json.dumps({k:round(v["mean"],4) for k,v in values.items()}),flush=True)


if __name__ == "__main__":
    main()
