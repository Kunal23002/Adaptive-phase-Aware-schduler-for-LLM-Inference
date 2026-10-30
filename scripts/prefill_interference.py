"""Compare an ongoing response alone, with a short arrival, and with a long arrival."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import statistics

from baseline_requests import ROOT, run_case


def stream_gaps(row, arrival=None):
    events = row["content_events"]
    gaps = [(left, right, right - left) for left, right in zip(events, events[1:])]
    after = [gap for left, right, gap in gaps if arrival is not None and right > arrival]
    before = [gap for left, right, gap in gaps if arrival is not None and right <= arrival]
    return {
        "median_gap_s": statistics.median(g[2] for g in gaps) if gaps else None,
        "max_gap_s": max((g[2] for g in gaps), default=None),
        "max_gap_ending_after_B_submission_s": max(after, default=None),
        "median_gap_before_B_submission_s": statistics.median(before) if before else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    # Count the actual local tokenization without loading another model instance.
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(ROOT / "models/Llama-3.2-3B-Instruct-4bit/tokenizer.json"))
    a = "Amber: Write a detailed numbered list of 100 practical uses for a notebook. Keep going until all 100 are listed."
    short = "Birch: Briefly name one useful tree."
    long = "Birch: Read the following reference words.\n" + "oak birch cedar maple pine. " * 600 + "\nBriefly name one useful tree."
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = ROOT / "results" / f"prefill-interference-{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    report = {
        "mlx_lm_version": version("mlx-lm"), "mlx_version": version("mlx"),
        "model": json.loads((ROOT / "configs/baseline.json").read_text())["model_repository"],
        "model_revision": json.loads((ROOT / "configs/baseline.json").read_text())["model_revision"],
        "prompts": {"A": a, "B_short": short, "B_long": long},
        "local_token_counts_including_tokenizer_defaults": {
            "A": len(tokenizer.encode(a).ids), "B_short": len(tokenizer.encode(short).ids),
            "B_long": len(tokenizer.encode(long).ids)},
        "arrival_trigger": "B submitted after A's eighth nonempty streamed content event",
        "output_limits": {"A": 128, "B": 16}, "runs": [],
        "controls": "Fresh stock server per trial; identical warmup; greedy sampling; no seed; all engine concurrency/prefill/cache settings unchanged. Raw HTTP completions. Content events are not token or GPU timestamps; arrival is client-side, not prefill start. No GPU or memory profiling.",
    }
    for trial in range(1, args.repetitions + 1):
        modes = ["alone", "short_prefill", "long_prefill"]
        shift = (trial - 1) % len(modes)
        modes = modes[shift:] + modes[:shift]
        for mode in modes:
            prompts = [a, long if mode == "long_prefill" else short]
            result = run_case(mode, trial, folder, prompts=prompts,
                              output_limits=(128, 16), event_after=8)
            row_a = result["requests"][0]
            row_b = result["requests"][1] if len(result["requests"]) > 1 else None
            result["A_gaps"] = stream_gaps(row_a, row_b["submitted"] if row_b else None)
            if row_b:
                if not row_a["first_content"] <= row_b["submitted"] < row_a["completed"]:
                    raise RuntimeError("B did not arrive during A's response")
            report["runs"].append(result)
            (folder / "measurements.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps({"mode": mode, "trial": trial, "A_gaps": result["A_gaps"],
                              "B_first_content_latency_s": row_b["time_to_first_content_s"] if row_b else None}), flush=True)
    print(f"Measurements: {folder / 'measurements.json'}", flush=True)


if __name__ == "__main__":
    main()
