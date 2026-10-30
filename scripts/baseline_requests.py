"""Observe the unmodified local MLX-LM server; no custom scheduling policy."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
PROMPTS = [
    "Amber: Write a detailed numbered list of 100 practical uses for a notebook. Keep going until all 100 are listed.",
    "Birch: Write a detailed numbered list of 100 practical uses for a cardboard box. Keep going until all 100 are listed.",
]


def request_stream(base, prompt, request_id, first_event=None, max_tokens=64,
                   event_after=1):
    payload = {"model": "default_model", "prompt": prompt, "max_tokens": max_tokens,
               "temperature": 0.0, "stream": True,
               "stream_options": {"include_usage": True}}
    start = time.perf_counter()
    events, text, usage, finish = [], [], None, None
    req = Request(base + "/v1/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    done = False
    with urlopen(req, timeout=120) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                done = True
                break
            item = json.loads(data)
            if "error" in item:
                raise RuntimeError(item["error"])
            if item.get("usage"):
                usage = item["usage"]
            for choice in item.get("choices", []):
                content = choice.get("text", "")
                if content:
                    events.append(time.perf_counter())
                    text.append(content)
                    if first_event is not None and len(events) >= event_after:
                        first_event.set()
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    end = time.perf_counter()
    if not done or not events or usage is None:
        raise RuntimeError(f"Incomplete stream for {request_id}: done={done}, usage={usage}")
    return {"id": request_id, "submitted": start, "first_content": events[0],
            "completed": end, "content_events": events, "text": "".join(text),
            "usage": usage, "finish_reason": finish}


def run_case(mode, trial, folder, prompts=None, output_limits=(64, 64),
             event_after=1, prefill_step_size=None):
    prompts = PROMPTS if prompts is None else prompts
    if len(prompts) != len(output_limits):
        raise ValueError("Each prompt needs an output limit")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [sys.executable, "-m", "mlx_lm", "server", "--model",
               str(ROOT / "models/Llama-3.2-3B-Instruct-4bit"),
               "--host", "127.0.0.1", "--port", str(port)]
    if prefill_step_size is not None:
        if prefill_step_size < 1:
            raise ValueError("prefill_step_size must be positive")
        command += ["--prefill-step-size", str(prefill_step_size)]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    log_path = folder / f"{mode}-{trial}.server.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 90
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited; inspect {log_path}")
                try:
                    with urlopen(base + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Server startup timed out: {log_path}")
                time.sleep(0.25)
            request_stream(base, "Cedar: Say hello briefly.", "warmup")
            if mode == "alone":
                rows = [request_stream(base, prompts[0], "A", max_tokens=output_limits[0])]
            elif mode == "sequential":
                rows = [request_stream(base, p, chr(65 + i), max_tokens=limit)
                        for i, (p, limit) in enumerate(zip(prompts, output_limits))]
            else:
                first = threading.Event()
                gate = threading.Barrier(len(prompts)) if mode == "concurrent" else None
                arrivals = threading.Barrier(len(prompts) - 1) if len(prompts) > 2 and gate is None else None

                def submit(index):
                    if gate is not None:
                        gate.wait(timeout=10)
                    elif index > 0:
                        if not first.wait(timeout=120):
                            raise TimeoutError("A produced no first content")
                        if arrivals is not None:
                            arrivals.wait(timeout=10)
                    return request_stream(base, prompts[index], chr(65 + index),
                                          first if index == 0 else None,
                                          max_tokens=output_limits[index],
                                          event_after=event_after)

                with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
                    futures = [pool.submit(submit, i) for i in range(len(prompts))]
                    rows = [f.result() for f in futures]
            origin = min(r["submitted"] for r in rows)
            for row in rows:
                for key in ("submitted", "first_content", "completed"):
                    row[key] -= origin
                row["content_events"] = [t - origin for t in row["content_events"]]
                row["time_to_first_content_s"] = row["first_content"] - row["submitted"]
                row["latency_s"] = row["completed"] - row["submitted"]
            makespan = max(r["completed"] for r in rows)
            total_tokens = sum(r["usage"]["completion_tokens"] for r in rows)
            overlap = len(rows) > 1 and max(r["first_content"] for r in rows) < min(r["completed"] for r in rows)
            result = {"mode": mode, "trial": trial, "requests": rows,
                      "makespan_s": makespan, "total_completion_tokens": total_tokens,
                      "throughput_tokens_s": total_tokens / makespan,
                      "response_intervals_overlap": overlap,
                      "server_command": command, "server_log": str(log_path)}
            print(json.dumps({k: v for k, v in result.items() if k not in
                              ("requests", "server_command", "server_log")}), flush=True)
            return result
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = ROOT / "results" / f"baseline-{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    report = {"mlx_lm_version": version("mlx-lm"), "mlx_version": version("mlx"),
              "prompts": PROMPTS, "max_new_tokens": 64, "runs": [],
              "controls": "Fresh stock server and identical warmup for every trial; default cache retained within each trial; raw completions with distinct prefixes; no request seed; greedy sampling. No device profiling or internal instrumentation."}
    # Alternate mode order to reduce a fixed warm-up/thermal order bias.
    for trial in range(1, args.repetitions + 1):
        modes = ("sequential", "concurrent") if trial % 2 else ("concurrent", "sequential")
        for mode in modes:
            report["runs"].append(run_case(mode, trial, folder))
            (folder / "measurements.json").write_text(json.dumps(report, indent=2) + "\n")
    report["runs"].append(run_case("arrival_during_generation", 1, folder))
    (folder / "measurements.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Measurements: {folder / 'measurements.json'}", flush=True)


if __name__ == "__main__":
    main()
