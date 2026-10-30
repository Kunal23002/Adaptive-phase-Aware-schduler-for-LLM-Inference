"""Validate a completed sweep and export slide-friendly summary statistics."""

import argparse
import csv
import json
from pathlib import Path

from chunk_size_sweep import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    args = parser.parse_args()
    report = json.loads(args.measurements.read_text())
    runs = report["runs"]
    if report.get("pilot_only"):
        parser.error("Use the main sweep, not a pilot")
    keys = [(r["request_count"], r["chunk_size"], r["trial"]) for r in runs]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate conditions/trials")
    if len(runs) != 30 or set(keys) != {(n, c, t) for n in (2, 3) for c in (2048, 512, 128) for t in range(1, 6)}:
        raise ValueError(f"Incomplete sweep: {len(runs)}/30 conditions")
    for run in runs:
        if len(run["requests"]) != run["request_count"]:
            raise ValueError("Request count mismatch")
        for row in run["requests"]:
            limit = 128 if row["id"] == "A" else 16
            if row["usage"]["completion_tokens"] != limit or row["finish_reason"] != "length":
                raise ValueError("Output lengths are not controlled")
            if not row["submitted"] <= row["first_content"] <= row["completed"]:
                raise ValueError("Invalid request timeline")
    summary = summarize(runs)
    rows = []
    for group in summary:
        for metric, stats in group["metrics"].items():
            rows.append({"request_count": group["request_count"], "chunk_size": group["chunk_size"],
                         "trials": group["trials"], "metric": metric,
                         **{key: stats[key] for key in ("mean", "median", "stdev", "min", "max")}})
    destination = args.measurements.parent / "summary.csv"
    with destination.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"validated_trials": len(runs),
                      "measured_responses": sum(len(r["requests"]) for r in runs),
                      "summary_csv": str(destination),
                      "condition_means": [{"request_count": g["request_count"],
                                           "chunk_size": g["chunk_size"],
                                           **{k: round(v["mean"], 4) for k, v in g["metrics"].items()}}
                                          for g in summary]}, indent=2))


if __name__ == "__main__":
    main()
