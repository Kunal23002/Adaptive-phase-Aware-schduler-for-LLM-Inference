# Phase-Aware LLM Scheduling

An experimental benchmark for sharing a local LLM between concurrent requests.
Compare traditional scheduling, prefill/decode priorities, fixed token budgets,
adaptive budgets, and native MLX-LM continuous batching on Apple Silicon.

The central question is simple: **how much prompt processing should run before
returning to an answer that is already being generated?**

## What this project does

LLM inference has two useful scheduling boundaries:

- **Prefill** processes input tokens and builds the request's KV cache.
- **Decode** uses that state to generate additional tokens one at a time.

A long prefill turn can delay the next token of an ongoing answer. Smaller
chunks create more opportunities to return to decoding, but the incoming prompt
still needs all of its processing. This repository measures that trade-off.

The custom executor uses one loaded model and an independent KV cache per
request. It submits one request's work unit at a time and synchronizes before
the next. MLX provides parallel GPU computation within each call. This is
**application-level work allocation**, not OS scheduling, core placement, or a
demonstration of simultaneous prefill/decode GPU kernels.

## Scheduling policies

| Policy | Decision |
| --- | --- |
| FCFS | Complete requests in arrival order. |
| Round Robin | Rotate after one prefill chunk or one decode step. |
| SJF | Finish the request with the smallest prompt-based size estimate first. |
| HRRN | Consider waiting time relative to estimated size, with input-order ties. |
| Prefill / decode priority | Prefer ready work from the selected phase. |
| Balanced phases | Alternate between ready prefill and decode work units. |
| Fixed-budget rounds | Run one prefill chunk, then a round of ready decoders. |
| Count-adaptive | Allow 512 / 256 / 128 prefill tokens for 0 / 1–2 / 3+ ready decoders. |
| Timing-feedback | Estimate work costs and select a budget against a soft output-gap target. |

Round Robin uses work units, not equal-duration OS time slices. SJF and HRRN use
prompt length plus the common output allowance as a size proxy, not an oracle
for future runtime. The feedback targets are soft objectives, not guarantees.

A separate CPU-worker experiment explores one versus two workers. It is not
integrated into the core GPU executor and uses a different, much smaller workload.

## Selected findings

### Matched native/custom comparison

Same model, GPU, five prompts, all-at-once arrivals, greedy decoding, 32 output
tokens per request, and three trials per setting. These values come from one
comparison session; they are not pooled with earlier experiments.

| Setting | Mean first-token wait | Mean largest token gap | All requests finished | Output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Native MLX, 2,048-token prefill limit | 15.859 s | 0.128 s | 18.858 s | 8.522 |
| Native MLX, 128-token prefill limit | 5.904 s | 0.529 s | 10.493 s | 15.389 |
| Count-adaptive, one decode round | 4.240 s | 0.731 s | 12.198 s | 13.133 |

Native 128 completed this workload sooner and had higher mean throughput. The
count-adaptive policy started answers sooner on average, but had longer output
gaps. Native's own prefill configuration also changed the balance substantially.

![Native MLX versus count-based adaptive scheduling](docs/figures/native_comparison.png)

Native batches requests and uses asynchronous execution. The custom executor
uses synchronized, unbatched calls. This compares **whole implementations**;
it does not isolate scheduling policy from batching, padding, lookahead, or
observation boundaries. See the [full comparison](docs/NATIVE_COMPARISON_RESULTS.md).

### Other experiments

- **Traditional policies:** Round Robin reduced mean first-token waiting but
  increased output gaps. SJF reduced mean request completion time. Total workload
  time stayed around 11.3–11.5 seconds. [Results](docs/TRADITIONAL_POLICY_RESULTS.md)
- **Chunk sizes:** with three requests, reducing the native prefill limit from
  2,048 to 128 tokens reduced the ongoing response's mean largest streamed-output
  pause from 16.679 to 1.089 seconds. These are HTTP content-event gaps, not exact
  token intervals. [Results](docs/CHUNK_SIZE_RESULTS.md)
- **Adaptive rounds:** four decoder rounds improved observed average token
  spacing and completion versus fixed 128, while delaying first tokens.
  [Results](docs/ADAPTIVE_RESULTS.md)
- **Feedback and CPU workers:** additional experiments explore timing estimates
  and CPU-stream concurrency. Their workloads and claims remain separate.
  [Feedback](docs/FEEDBACK_RESULTS.md) · [CPU workers](docs/CPU_THREAD_RESULTS.md)

These are small, synthetic experiments on one Apple M1 with 8 GiB RAM and one
4-bit model. Three or five repeats do not establish a universal ranking.
Outliers and failed pilots remain documented rather than silently removed.

## Quick start

### 1. Run the lightweight checks

Python 3.11 is the recorded development version. Tests and saved-trace validation
use the standard library; they do not load weights, require MLX, or run inference.
From the repository root:

```sh
python3.11 -m unittest discover -s scripts -p 'test_*.py' -v
python3.11 scripts/check_recorded_results.py
```

The tests use fake models to check scheduling control flow, cache ownership,
early stopping, decoder rounds, feedback, and native observation wrappers.
They are correctness checks, not performance benchmarks.

### 2. Set up inference on an Apple Silicon Mac

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/inspect_environment.py
```

The measured runtime was MLX-LM 0.32.2 with MLX / MLX Metal 0.32.4 on macOS arm64.
`requirements.txt` pins that inference stack. `requirements.lock.txt` preserves
the complete recorded environment as a platform-specific snapshot. It is not a
cross-platform lock or a guarantee that old packages will remain available.

### 3. Fetch the model separately

Weights are **not included**. The original checkpoint occupies about 1.8 GB,
before the Python environment and runtime caches. Check available storage first.

```sh
python scripts/download_model.py --dry-run
python scripts/download_model.py
python scripts/smoke_generate.py
```

The helper downloads `mlx-community/Llama-3.2-3B-Instruct-4bit` at revision
`7f0dc925e0d0afb0322d96f9255cfddf2ba5636e` into
`models/Llama-3.2-3B-Instruct-4bit/`. A dry run queries metadata without downloading
weight files. Access and model-license requirements are governed by the upstream
repository. Do not put access tokens in source files.

### 4. Run an experiment

The benchmark runners use the local checkpoint and fixed, synthetic workloads.
Each writes a new timestamped directory under `results/`.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/traditional_policy_metrics.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/phase_policy_comparison.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/adaptive_comparison.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/feedback_comparison.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/native_comparison.py
```

These are separate experiments, not one command that must run every benchmark.
The [protocols](experiments/) explain settings, controls, and known limits.
The native/custom comparison reruns policies in the same shuffled trial blocks.
Earlier and later timing conventions should not be pooled.

To repeat the HTTP chunk sweep:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/chunk_size_sweep.py --repetitions 5
```

The HTTP runners launch a temporary server on `127.0.0.1` and close it afterward.
They require localhost binding permission as well as Metal access. Core GPU
runners need macOS with a usable Apple GPU; the optional CPU-time observer uses
macOS Mach APIs. GPU benchmarks are not run in CI.

## Inspect results without running a model

Recorded JSON traces and CSV exports are included under `results/`. See
[data provenance](results/README.md) for the snapshot inventory and caveats.
Validation replays request selection and checks budgets, token sequences,
timing identities, summary statistics, and CSV counts where supported.

```sh
python scripts/validate_adaptive_results.py results/adaptive-20261025T073640Z/measurements.json
python scripts/validate_native_comparison.py results/native-comparison-20261025T174041Z/measurements.json
```

To regenerate the charts from the recorded snapshots:

```sh
python -m pip install -r requirements-plots.txt
python scripts/plot_traditional_results.py
python scripts/plot_chunk_results.py
python scripts/plot_adaptive_results.py
python scripts/plot_native_results.py
```

The plot scripts write PNG/SVG figures and selected trial CSVs under
`docs/figures/`. Their input paths deliberately identify the recorded experiments,
not whichever benchmark happened to run most recently.

## Metrics

| Metric | Meaning |
| --- | --- |
| TTFT | Time from request arrival to its first available output token. |
| Request completion | Time from arrival until the response finishes or reaches its output limit. |
| TPOT | Average token spacing after the first token, including scheduling waits. |
| Mean largest token gap | Average of the longest adjacent-token interval for each request. |
| Makespan | Time until the final request finishes. |
| Output throughput | Total generated output tokens divided by workload duration. |

Request metrics are averaged within a trial, then across trial means. Makespan
and throughput are calculated per trial, then averaged. Native observations use
public batch-return boundaries; HTTP content events can contain multiple tokens.
See [metric formulas and aggregation](docs/METRICS.md).

## Repository map

```text
scripts/
  fcfs_round_robin.py          Shared GPU-backed executor and policy selection
  feedback_budget.py          Timing-feedback budget controller
  five_prompt_workload.py     Fixed synthetic workload
  *_comparison.py             Experiment runners
  validate_*.py               Saved-trace validators
  test_*.py                   Fake-model tests
  plot_*.py                   Rebuild figures from recorded measurements
configs/baseline.json         Checkpoint revision and initial protocol metadata
experiments/                 Experiment protocols
docs/                       Results, interpretation, and metric definitions
docs/figures/               Generated charts and selected trial tables
results/                    Included benchmark snapshots; new runs are ignored
.github/workflows/checks.yml Lightweight tests and recorded-result checks
```

The implementation lives in `scripts/`; this is a benchmark and research codebase,
not a packaged inference server. Workload settings are defined by the runners;
`configs/baseline.json` is metadata, not a universal runner configuration.

## References

- [MLX](https://github.com/ml-explore/mlx) and [MLX-LM](https://github.com/ml-explore/mlx-lm)
- [vLLM: chunked prefill and optimization](https://docs.vllm.ai/en/stable/configuration/optimization/#chunked-prefill)
- [OSTEP: Scheduling Introduction](https://pages.cs.wisc.edu/~remzi/OSTEP/cpu-sched.pdf)
- [SARATHI](https://arxiv.org/abs/2308.16369), Agrawal et al. (2023)
- [DeepSpeed-FastGen](https://arxiv.org/abs/2401.08671), Holmes et al. (2024)

vLLM and the paper systems provide research context; their performance gains are
not measurements from this repository. Model weights and dependencies retain
their upstream licenses. See [third-party notices](THIRD_PARTY_NOTICES.md).
