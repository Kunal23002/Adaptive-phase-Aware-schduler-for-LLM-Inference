"""Create the count-adaptive presentation figure from recorded trials."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/adaptive-20261025T073640Z/measurements.json"
DEST = ROOT / "docs/figures"
CASES = ["fixed128", "adaptive1", "adaptive4"]
LABELS = ["Fixed 128", "Adaptive\n1 round", "Adaptive\n4 rounds"]


def main():
    data = json.loads(SOURCE.read_text())
    rows = []
    for run in data["runs"]:
        if run["case"] not in CASES:
            continue
        counts = Counter(step["phase"] for step in run["trace"])
        assert counts["decode"] == 155
        assert counts["prefill"] == (14 if run["case"] == "fixed128" else 9)
        rows.append({"case": run["case"], "trial": run["trial"],
                     "prefill_chunks": counts["prefill"], "decode_steps": counts["decode"],
                     **run["metrics"]})
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / "adaptive_policy_trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.patch.set_facecolor("#FAFBFC")
    fig.subplots_adjust(left=.16, right=.95, top=.78, bottom=.20, hspace=.65, wspace=.5)
    fig.text(.05, .95, "Count-based adaptation: faster completion, later first tokens",
             fontsize=24, weight="bold", color="#172B40")
    fig.text(.05, .90, "5 prompts arriving together · 3 trials per setting · 32 output tokens per request",
             fontsize=15, color="#526477")
    fig.text(.05, .855, "Ready decoders: 0 → 512-token budget, 1–2 → 256, 3+ → 128. Then give every decoder a turn.",
             fontsize=14, color="#526477")
    metrics = ["ttft_s", "end_to_end_s", "max_token_gap_s", "makespan_s"]
    titles = ["Time to first token", "Time to finish a request",
              "Average largest token gap", "Time to finish all 5 requests"]
    for ax, key, title, color, upper in zip(
        axes.flat, metrics, titles,
        ["#137F86", "#C57135", "#795AA5", "#4269A3"], [7, 16, 1, 16],
    ):
        samples = [[r[key] for r in rows if r["case"] == c] for c in CASES]
        assert all(len(values) == 3 for values in samples)
        averages = [mean(v) for v in samples]
        deviations = [stdev(v) for v in samples]
        for case, avg in zip(CASES, averages):
            assert abs(avg - data["summary"][case][key]["mean"]) < 1e-9
        ax.set_facecolor("#FAFBFC")
        ax.barh(range(3), averages, height=.5, color=color, alpha=.9,
                xerr=deviations, error_kw={"ecolor": "#172B40", "capsize": 4})
        for y, (values, avg, sd) in enumerate(zip(samples, averages, deviations)):
            ax.scatter(values, [y-.08, y, y+.08], s=18, color="#172B40", zorder=4)
            ax.text(avg + sd + upper*.025, y,
                    f"{avg:.3f} s" if key == "max_token_gap_s" else f"{avg:.2f} s",
                    va="center", weight="bold", color="#172B40", fontsize=14)
        ax.set_yticks(range(3), LABELS)
        ax.invert_yaxis()
        ax.set_xlim(0, upper)
        ax.set_xlabel("Seconds (lower is better)", fontsize=12, labelpad=9)
        ax.set_title(title, loc="left", fontsize=18, weight="bold", color="#172B40", pad=18)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DAE2E8", linewidth=.8)
        ax.tick_params(length=0, labelcolor="#34495E")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.05, .12, "Per run: Fixed 128 uses 14 prefill chunks + 155 decode steps. Each adaptive variant uses 9 + 155.",
             fontsize=12, color="#526477")
    fig.text(.05, .08, "Bars: mean across 3 trials. Dots: individual trials. Whiskers: ±1 sample standard deviation.",
             fontsize=12, color="#526477")
    fig.text(.05, .04, "Unbatched GPU executor · Llama 3.2 3B, 4-bit · Source: adaptive-20261025T073640Z/measurements.json",
             fontsize=11, color="#526477")
    for suffix in ["png", "svg"]:
        path = DEST / f"adaptive_count_results.{suffix}"
        fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
