"""Rebuild the presentation chart from the original baseline measurements.

Requires Matplotlib. No model loading or inference occurs.
"""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/traditional-policies-20261025T004919Z/measurements.json"
DEST = ROOT / "docs/figures"
POLICIES = ["fcfs", "round_robin", "sjf", "hrrn"]
LABELS = ["FCFS", "Round Robin", "SJF", "HRRN"]


def main():
    data = json.loads(SOURCE.read_text())
    DEST.mkdir(parents=True, exist_ok=True)
    rows = [
        {"policy": run["policy"], "trial": run["trial"], **run["metrics"]}
        for run in data["runs"]
    ]
    for run, row in zip(data["runs"], rows):
        counts = Counter(step["phase"] for step in run["trace"])
        assert counts == {"prefill": 14, "decode": 155}
        row.update(prefill_chunks=counts["prefill"], decode_steps=counts["decode"])
    with (DEST / "traditional_policy_trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(16, 11.5))
    fig.patch.set_facecolor("#FAFBFC")
    fig.subplots_adjust(left=.14, right=.95, bottom=.23, top=.81, wspace=.42, hspace=.65)
    fig.text(.06, .95, "Traditional scheduling: latency and output smoothness",
             fontsize=25, weight="bold", color="#172B40")
    fig.text(.06, .91, "5 prompts arriving together · 3 trials per policy · 32 output tokens per request",
             fontsize=15, color="#526477")
    fig.text(.06, .875, "Per run: 5 prefill phases + 5 decode phases, executed as 14 prefill chunks + 155 decode steps",
             fontsize=13, color="#526477")

    for ax, key, title, color, scale, unit in zip(
        axes.flat, ["ttft_s", "end_to_end_s", "max_token_gap_s", "makespan_s"],
        ["Time to first token", "Time to finish a request",
         "Average largest token gap", "Time to finish all 5 requests"],
        ["#137F86", "#C57135", "#795AA5", "#4269A3"],
        [1, 1, 1000, 1], ["s", "s", "ms", "s"],
    ):
        samples = [[r[key] for r in rows if r["policy"] == p] for p in POLICIES]
        assert all(len(v) == 3 for v in samples)
        averages = [mean(v) for v in samples]
        deviations = [stdev(v) for v in samples]
        for p, value in zip(POLICIES, averages):
            assert abs(value - data["summary"][p][key]["mean"]) < 1e-9
        samples = [[v * scale for v in values] for values in samples]
        averages = [v * scale for v in averages]
        deviations = [v * scale for v in deviations]
        ax.set_facecolor("#FAFBFC")
        ax.barh(range(4), averages, height=.53, color=color, alpha=.9,
                xerr=deviations, error_kw={"ecolor": "#172B40", "capsize": 4})
        for y, (values, avg, sd) in enumerate(zip(samples, averages, deviations)):
            ax.scatter(values, [y - .09, y, y + .09], s=20,
                       color="#172B40", zorder=4)
            label = f"{avg:.1f} {unit}" if unit == "ms" else f"{avg:.2f} {unit}"
            ax.text(avg + sd + (.22 if unit == "s" else 20), y, label, va="center",
                    fontsize=15, weight="bold", color="#172B40")
        ax.set_yticks(range(4), LABELS)
        ax.invert_yaxis()
        ax.set_xlim(0, 13.5 if unit == "s" else 1200)
        ax.set_xticks([0, 3, 6, 9, 12] if unit == "s" else [0, 300, 600, 900, 1200])
        axis_label = "Seconds from arrival" if unit == "s" else "Milliseconds between output tokens"
        ax.set_xlabel(f"{axis_label} (lower is better)", fontsize=12, labelpad=10)
        ax.set_title(title, loc="left", fontsize=19, weight="bold", pad=20,
                     color="#172B40")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DAE2E8", linewidth=.8)
        ax.tick_params(axis="both", length=0, labelcolor="#34495E")
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.text(.06, .15, "Bars: mean across 3 trials. Dots: individual trials. Whiskers: ±1 sample standard deviation.",
             fontsize=12, color="#526477")
    fig.text(.06, .115, "Largest gap: find each request's longest output-token pause, then average across requests and trials.",
             fontsize=12, color="#526477")
    fig.text(.06, .08, "Single GPU, unbatched executor · 128-token chunks · First token comes from the final prefill chunk.",
             fontsize=12, color="#526477")
    fig.text(.06, .04, "Llama 3.2 3B Instruct, 4-bit · Source: traditional-policies-20261025T004919Z/measurements.json",
             fontsize=10, color="#526477")
    for suffix in ["png", "svg"]:
        target = DEST / f"traditional_policies.{suffix}"
        fig.savefig(target, dpi=160, facecolor=fig.get_facecolor())
        print(target)
    plt.close(fig)


if __name__ == "__main__":
    main()
