"""Plot native MLX versus count-adaptive results from the matched experiment."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/native-comparison-20261025T174041Z/measurements.json"
DEST = ROOT / "docs/figures"
CASES = ["native2048", "native128", "count_adaptive"]
LABELS = ["Native MLX\n2,048 chunk", "Native MLX\n128 chunk", "Our count-based\nadaptive"]


def main():
    data = json.loads(SOURCE.read_text())
    summary = data["summary"]
    DEST.mkdir(parents=True, exist_ok=True)
    rows = [{"case": r["case"], "trial": r["trial"], **r["metrics"]}
            for r in data["runs"] if r["case"] in CASES]
    assert len(rows) == 9
    with (DEST / "native_comparison_trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.patch.set_facecolor("#FAFBFC")
    fig.subplots_adjust(left=.18, right=.95, top=.80, bottom=.21, wspace=.60, hspace=.65)
    fig.text(.05, .95, "Native MLX and our scheduler: different latency trade-offs",
             fontsize=24, weight="bold", color="#172B40")
    fig.text(.05, .90, "Matched experiment: same 5 prompts, all arriving together · 3 trials · 32 output tokens each",
             fontsize=14, color="#526477")
    fig.text(.05, .855, "Fresh runs of each implementation. Timing-aware policies are omitted from this comparison.",
             fontsize=13, color="#526477")
    keys = ["ttft_s", "output_completion_s", "max_token_gap_s", "makespan_s"]
    titles = ["Time to first token", "Time to finish a request",
              "Average largest token gap", "Time to finish all 5 requests"]
    for ax, key, title, color, upper in zip(
        axes.flat, keys, titles, ["#137F86", "#C57135", "#795AA5", "#4269A3"],
        [23, 25, 1.1, 25],
    ):
        means = [summary[c][key]["mean"] for c in CASES]
        sd = [summary[c][key]["stdev"] for c in CASES]
        ax.set_facecolor("#FAFBFC")
        ax.barh(range(3), means, height=.5, color=color, alpha=.9, xerr=sd,
                error_kw={"ecolor": "#172B40", "capsize": 4})
        for y, (case, avg, err) in enumerate(zip(CASES, means, sd)):
            values = summary[case][key]["values"]
            assert len(values) == 3 and abs(sum(values)/3-avg) < 1e-9
            ax.scatter(values, [y-.08, y, y+.08], s=18, color="#172B40", zorder=4)
            label = f"{avg:.3f} s" if key == "max_token_gap_s" else f"{avg:.2f} s"
            ax.text(avg+err+upper*.025, y, label, va="center", fontsize=14,
                    weight="bold", color="#172B40")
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
    fig.text(.05, .13, "Bars: mean over 3 trials. Dots: individual trials. Whiskers: ±1 sample standard deviation.",
             fontsize=12, color="#526477")
    fig.text(.05, .09, "Native batches requests; our executor uses synchronized unbatched calls. This compares whole implementations.",
             fontsize=12, color="#526477")
    fig.text(.05, .045, "Same GPU and Llama 3.2 3B, 4-bit · Source: native-comparison-20261025T174041Z/measurements.json",
             fontsize=11, color="#526477")
    for suffix in ["png", "svg"]:
        path = DEST / f"native_comparison.{suffix}"
        fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
