"""Plot recorded chunk-size sweep statistics without running inference."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/chunk-sweep-20261025T001156Z/summary.csv"
DEST = ROOT / "docs/figures"


def main():
    with SOURCE.open() as f:
        rows = list(csv.DictReader(f))
    stats = {(int(r["request_count"]), int(r["chunk_size"]), r["metric"]): r
             for r in rows}
    assert len(stats) == 30 and all(int(r["trials"]) == 5 for r in rows)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14,
                         "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(17, 8.5))
    fig.patch.set_facecolor("#FAFBFC")
    fig.subplots_adjust(left=.07, right=.98, top=.72, bottom=.29, wspace=.3)
    fig.text(.05, .93, "Prefill chunk size: smoother output, similar total time",
             fontsize=25, weight="bold", color="#172B40")
    fig.text(.05, .875, "A is already decoding when one or two long prompts arrive. Five trials per setting.",
             fontsize=15, color="#526477")
    chunks = [2048, 512, 128]
    titles = ["Largest pause in A's output", "Newcomer waiting time", "Time to finish all requests"]
    metrics = ["A_max_gap_s", "newcomer_mean_first_content_s", "makespan_s"]
    for ax, title, metric, upper in zip(axes, titles, metrics, [23, 25, 31]):
        ax.set_facecolor("#FAFBFC")
        for n, offset, color in [(2, -.19, "#137F86"), (3, .19, "#C57135")]:
            means = [float(stats[n, c, metric]["mean"]) for c in chunks]
            sd = [float(stats[n, c, metric]["stdev"]) for c in chunks]
            xs = [i + offset for i in range(3)]
            ax.bar(xs, means, width=.34, color=color, label=f"{n} requests total",
                   yerr=sd, error_kw={"ecolor": "#34495E", "capsize": 3})
            for x, y, err in zip(xs, means, sd):
                ax.text(x, y + err + (1.25 if n == 2 else .35), f"{y:.2f}", ha="center", va="bottom",
                        fontsize=12, weight="bold", color="#172B40")
        ax.set_title(title, loc="left", fontsize=17, weight="bold", pad=20, color="#172B40")
        ax.set_xticks(range(3), ["2,048", "512", "128"])
        ax.set_xlabel("Prefill chunk limit (tokens)", fontsize=13, labelpad=12)
        ax.set_ylim(0, upper)
        ax.set_ylabel("Seconds (lower is better)", fontsize=12)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DAE2E8", linewidth=.8)
        ax.tick_params(length=0, labelcolor="#34495E")
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.05, .835),
               ncol=2, frameon=False, fontsize=14)
    fig.text(.05, .18, "Bars: mean over 5 trials. Whiskers: ±1 sample standard deviation. Cohorts are separate workloads.",
             fontsize=12, color="#526477")
    fig.text(.05, .13, "Pauses use streamed content events, not exact token timing. Newcomer waiting starts at its own submission.",
             fontsize=12, color="#526477")
    fig.text(.05, .08, "Native MLX-LM batching · Llama 3.2 3B, 4-bit · A: 128 output tokens · Each newcomer: 16 output tokens",
             fontsize=12, color="#526477")
    fig.text(.05, .035, "Source: chunk-sweep-20261025T001156Z/summary.csv. Chunk limit applies per sequence, not to the whole batch.",
             fontsize=11, color="#526477")
    DEST.mkdir(parents=True, exist_ok=True)
    for suffix in ["png", "svg"]:
        target = DEST / f"chunk_size_results.{suffix}"
        fig.savefig(target, dpi=160, facecolor=fig.get_facecolor())
        print(target)
    plt.close(fig)


if __name__ == "__main__":
    main()
