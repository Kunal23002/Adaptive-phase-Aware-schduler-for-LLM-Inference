"""Offline adaptive budget pilot and decode-round frequency sensitivity."""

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


CASES = {
    "fixed128": ("fixed_rounds", 128, 1),
    "fixed256": ("fixed_rounds", 256, 1),
    "fixed512": ("fixed_rounds", 512, 1),
    "adaptive1": ("adaptive_rounds", 128, 1),
    "adaptive4": ("adaptive_rounds", 128, 4),
}


def main():
    import mlx.core as mx
    from mlx_lm import load

    folder = ROOT / "results" / ("adaptive-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    folder.mkdir(parents=True, exist_ok=False)
    model, tokenizer = load(str(ROOT / "models/Llama-3.2-3B-Instruct-4bit"))
    workload = prompts()
    inputs = [tokenizer.encode(p) for p in workload]
    report = {"versions": {k: version(k) for k in ("mlx", "mlx-lm")},
              "model_revision": json.loads((ROOT/"configs/baseline.json").read_text())["model_revision"],
              "prompts": workload, "prompt_token_counts": list(map(len, inputs)),
              "cases": CASES, "output_cap": 32, "trials": 3,
              "rule": "Before each prefill: 0 decoders=>512; 1-2=>256; >=3=>128. Then snapshot all ready decoders for 1 or 4 rounds, one token each per round. Includes newly ready decoder.",
              "execution": "All arrivals zero; independent caches; unbatched synchronized GPU model calls; no CPU-per-request placement or GPU kernel preemption.",
              "runs": []}
    checks = [tokenizer.encode("Count from one to twenty:"), tokenizer.encode("List the months:")]
    expected = execute(model, tokenizer, checks, "fcfs", chunk=8, limit=8)
    report["correctness_checks"] = {}
    for name, (policy, chunk, rounds) in CASES.items():
        check = execute(model, tokenizer, checks, policy, chunk=chunk, limit=8, decode_rounds=rounds)
        matches = [r["generated_tokens"] for r in check["requests"]] == [r["generated_tokens"] for r in expected["requests"]]
        assert matches, name
        report["correctness_checks"][name] = matches
    rng = random.Random(259)
    for trial in range(1, 4):
        order = list(CASES)
        rng.shuffle(order)
        for name in order:
            policy, chunk, rounds = CASES[name]
            execute(model, tokenizer, [tokenizer.encode("Say hello.")], "fcfs", limit=4)
            mx.clear_cache()
            run = execute(model, tokenizer, inputs, policy, chunk=chunk, decode_rounds=rounds)
            run.update(case=name, trial=trial)
            add_metrics(run)
            steps = run["trace"]
            run["metrics"].update(
                phase_switches=sum(a["phase"] != b["phase"] for a, b in zip(steps, steps[1:])),
                work_units=len(steps),
                prefill_service_s=sum(s["ended_s"] - s["started_s"] for s in steps if s["phase"] == "prefill"),
                decode_service_s=sum(s["ended_s"] - s["started_s"] for s in steps if s["phase"] == "decode"),
                host_residual_s=run["makespan_s"] - sum(s["ended_s"] - s["started_s"] for s in steps))
            report["runs"].append(run)
            (folder/"measurements.json").write_text(json.dumps(report, indent=2)+"\n")
            print(json.dumps({"case": name, "trial": trial, **run["metrics"]}), flush=True)
    report["summary"] = {
        name: {key: {"mean": statistics.mean(r["metrics"][key] for r in report["runs"] if r["case"] == name),
                     "stdev": statistics.stdev(r["metrics"][key] for r in report["runs"] if r["case"] == name)}
               for key in report["runs"][0]["metrics"]} for name in CASES}
    (folder/"measurements.json").write_text(json.dumps(report, indent=2)+"\n")
    with (folder/"per_request_metrics.csv").open("w", newline="") as source:
        fields = ["case", "trial", "id", "ttft_s", "end_to_end_s", "tpot_s", "max_token_gap_s"]
        writer = csv.DictWriter(source, fieldnames=fields)
        writer.writeheader()
        for run in report["runs"]:
            for row in run["requests"]:
                writer.writerow({key: run[key] if key in ("case", "trial") else row[key] for key in fields})
    print("RESULTS", folder, flush=True)
    for name, metrics in report["summary"].items():
        print(name, json.dumps({k: round(v["mean"], 4) for k, v in metrics.items()}), flush=True)


if __name__ == "__main__":
    main()
