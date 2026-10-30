"""Feedback-target pilot versus fresh fixed/count-based controls, offline."""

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


CASES = {"fixed128": ("fixed_rounds", 0.5), "count_adaptive": ("adaptive_rounds", 0.5),
         "feedback500ms": ("feedback_rounds", 0.5), "feedback1000ms": ("feedback_rounds", 1.0)}


def main():
    import mlx.core as mx
    from mlx_lm import load

    folder = ROOT/"results"/("feedback-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    folder.mkdir(parents=True, exist_ok=False)
    model, tokenizer = load(str(ROOT/"models/Llama-3.2-3B-Instruct-4bit"))
    workload = prompts()
    inputs = [tokenizer.encode(p) for p in workload]
    report = {"versions": {k: version(k) for k in ("mlx", "mlx-lm")},
              "device": str(mx.default_device()),
              "model_revision": json.loads((ROOT/"configs/baseline.json").read_text())["model_revision"],
              "prompts": workload, "prompt_token_counts": list(map(len, inputs)),
              "cases": CASES, "output_cap": 32, "trials": 3,
              "rule": "Largest chunk in 32/64/128/256/512 predicted to fit gap target after oldest token age and full decoder-round reserve; safety 1.2, EWMA alpha .25, priors .0035s/prefill-token and .05s/decode-step. No decoders=>128; infeasible=>32 for prefill progress. One round per prefill.",
              "execution": "All arrivals zero; synchronized unbatched shared model; independent KV caches; no downloads.",
              "runs": []}
    checks = [tokenizer.encode("Count from one to twenty:"), tokenizer.encode("List the months:")]
    expected = execute(model, tokenizer, checks, "fcfs", chunk=8, limit=8)
    report["correctness_checks"] = {}
    for name, (policy, target) in CASES.items():
        check = execute(model, tokenizer, checks, policy, limit=8, target_gap_s=target)
        assert [r["generated_tokens"] for r in check["requests"]] == [r["generated_tokens"] for r in expected["requests"]]
        report["correctness_checks"][name] = True
    rng = random.Random(259)
    for trial in range(1, 4):
        order = list(CASES)
        rng.shuffle(order)
        for name in order:
            policy, target = CASES[name]
            execute(model, tokenizer, [tokenizer.encode("Say hello.")], "fcfs", limit=4)
            mx.clear_cache()
            run = execute(model, tokenizer, inputs, policy, target_gap_s=target)
            run.update(case=name, trial=trial, target_gap_s=target if policy == "feedback_rounds" else None)
            add_metrics(run)
            gaps = [b-a for row in run["requests"] for a,b in zip(row["token_times_s"], row["token_times_s"][1:])]
            run["metrics"].update(gap_over_500ms_fraction=sum(g>0.5 for g in gaps)/len(gaps),
                                  gap_over_1000ms_fraction=sum(g>1 for g in gaps)/len(gaps),
                                  pooled_gap_p95_s=statistics.quantiles(gaps, n=100, method="inclusive")[94],
                                  worst_gap_s=max(gaps),
                                  phase_switches=sum(a["phase"] != b["phase"] for a,b in zip(run["trace"], run["trace"][1:])),
                                  work_units=len(run["trace"]))
            report["runs"].append(run)
            (folder/"measurements.json").write_text(json.dumps(report, indent=2)+"\n")
            print(json.dumps({"case": name, "trial": trial, **run["metrics"]}), flush=True)
    report["summary"] = {name: {key: {"mean": statistics.mean(r["metrics"][key] for r in report["runs"] if r["case"]==name),
                                      "median": statistics.median(r["metrics"][key] for r in report["runs"] if r["case"]==name),
                                      "stdev": statistics.stdev(r["metrics"][key] for r in report["runs"] if r["case"]==name),
                                      "values": [r["metrics"][key] for r in report["runs"] if r["case"]==name]}
                               for key in report["runs"][0]["metrics"]} for name in CASES}
    (folder/"measurements.json").write_text(json.dumps(report, indent=2)+"\n")
    with (folder/"per_request_metrics.csv").open("w", newline="") as source:
        fields = ["case", "trial", "id", "ttft_s", "end_to_end_s", "tpot_s", "max_token_gap_s"]
        writer = csv.DictWriter(source, fieldnames=fields)
        writer.writeheader()
        for run in report["runs"]:
            for row in run["requests"]:
                writer.writerow({k: run[k] if k in ("case", "trial") else row[k] for k in fields})
    print("RESULTS", folder, flush=True)
    for name, metrics in report["summary"].items():
        print(name, json.dumps({k: round(v["mean"], 4) for k,v in metrics.items()}), flush=True)


if __name__ == "__main__":
    main()
