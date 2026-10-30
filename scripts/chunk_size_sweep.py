"""Repeated fixed-workload comparison of stock prefill chunk budgets."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import random
import statistics

from baseline_requests import ROOT, run_case
from prefill_interference import stream_gaps


CHUNKS = [2048, 512, 128]


def summarize(runs):
    groups = []
    for count in sorted({r["request_count"] for r in runs}):
        for chunk in CHUNKS:
            items = [r for r in runs if r["request_count"] == count and r["chunk_size"] == chunk]
            if not items:
                continue
            fields = {
                "A_max_gap_s": [r["A_gaps"]["max_gap_s"] for r in items],
                "A_latency_s": [r["requests"][0]["latency_s"] for r in items],
                "newcomer_mean_first_content_s": [statistics.mean(x["time_to_first_content_s"] for x in r["requests"][1:]) for r in items],
                "makespan_s": [r["makespan_s"] for r in items],
                "output_throughput_tokens_s": [r["throughput_tokens_s"] for r in items],
            }
            groups.append({"request_count": count, "chunk_size": chunk, "trials": len(items),
                           "metrics": {key: {"mean": statistics.mean(values),
                                               "median": statistics.median(values),
                                               "stdev": statistics.stdev(values) if len(values) > 1 else None,
                                               "min": min(values), "max": max(values), "values": values}
                                       for key, values in fields.items()}})
    return groups


def checked_case(count, chunk, trial, folder):
    a = "Amber: Write a detailed numbered list of 100 practical uses for a notebook. Keep going until all 100 are listed."
    repetitions = 600 if count == 2 else 300
    prompts = [a] + [f"{name}: Read the following reference words.\n" +
                     "oak birch cedar maple pine. " * repetitions +
                     "\nBriefly name one useful tree." for name in ("Birch", "Dahlia")[:count - 1]]
    result = run_case(f"n{count}-chunk{chunk}", trial, folder, prompts=prompts,
                      output_limits=[128] + [16] * (count - 1),
                      event_after=8, prefill_step_size=chunk)
    result.update(request_count=count, chunk_size=chunk)
    a_row = result["requests"][0]
    result["A_gaps"] = stream_gaps(a_row, min(x["submitted"] for x in result["requests"][1:]))
    for row in result["requests"]:
        expected = 128 if row["id"] == "A" else 16
        if row["usage"]["completion_tokens"] != expected or row["finish_reason"] != "length":
            raise RuntimeError(f"Unexpected output count/reason: {row['id']}")
        if row["id"] != "A" and not a_row["first_content"] <= row["submitted"] < a_row["completed"]:
            raise RuntimeError("New request did not arrive during A's generation")
    print(json.dumps({"request_count": count, "chunk_size": chunk, "trial": trial,
                      "A_max_gap_s": result["A_gaps"]["max_gap_s"],
                      "newcomer_first_content_s": [r["time_to_first_content_s"] for r in result["requests"][1:]]}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = ROOT / "results" / f"chunk-sweep-{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    print(f"RESULTS_DIRECTORY={folder}", flush=True)
    config = json.loads((ROOT / "configs/baseline.json").read_text())
    report = {"versions": {k: version(k) for k in ("mlx-lm", "mlx", "transformers")},
              "model": config["model_repository"], "model_revision": config["model_revision"],
              "chunks": CHUNKS, "request_counts": [2, 3], "runs": [],
              "arrival": "Newcomers released together after A's eighth nonempty content event; actual timestamps recorded.",
              "workloads": "Two requests: A plus one ~4200-token newcomer. Three requests: A plus two ~2100-token newcomers. Similar total prompt work, not identical per-request lengths; compare chunk sizes within each cohort.",
              "controls": "Fresh offline stock server and identical warmup per trial; only prefill-step-size differs within each request-count cohort. Default batch capacities and cache retained. No device profiling or peak-memory measurements.",
              "order_seed": 259, "pilot_only": args.pilot_only}
    (folder / "measurements.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.pilot_only:
        report["runs"].append(checked_case(3, 2048, 0, folder))
    else:
        rng = random.Random(report["order_seed"])
        for trial in range(1, args.repetitions + 1):
            conditions = [(count, chunk) for count in (2, 3) for chunk in CHUNKS]
            rng.shuffle(conditions)
            for count, chunk in conditions:
                report["runs"].append(checked_case(count, chunk, trial, folder))
                report["summary"] = summarize(report["runs"])
                (folder / "measurements.json").write_text(json.dumps(report, indent=2) + "\n")
    report["summary"] = summarize(report["runs"])
    (folder / "measurements.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"COMPLETED={folder / 'measurements.json'}", flush=True)


if __name__ == "__main__":
    main()
