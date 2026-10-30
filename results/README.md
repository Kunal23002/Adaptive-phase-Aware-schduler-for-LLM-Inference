# Recorded benchmark snapshots

These JSON traces and CSV tables were recorded on an Apple M1 with 8 GiB RAM,
using MLX-LM 0.32.2, MLX 0.32.4 and the pinned Llama 3.2 3B Instruct 4-bit model.
The prompts are synthetic. No weights or private user requests are included.

| Snapshot | Scope |
| --- | --- |
| `baseline-20261024T231901Z` | Stock HTTP behavior, sequential/concurrent requests |
| `prefill-interference-20261024T232554Z` | Incoming prompt interference with ongoing output |
| `chunk-sweep-20261025T001115Z` | Revised three-request pilot, excluded from main means |
| `chunk-sweep-20261025T001156Z` | Main 30-trial native chunk-size sweep |
| `fcfs-rr-20261025T004326Z` | Initial FCFS / Round Robin custom-executor comparison |
| `traditional-policies-20261025T004919Z` | Four-policy baseline, 12 runs / 60 responses |
| `phase-policies-20261025T033609Z` | Explicit phase-priority policies |
| `adaptive-20261025T073640Z` | Fixed/adaptive budgets, 15 runs / 75 responses |
| `feedback-20261025T165106Z` | Timing-feedback pilot, 12 runs / 60 responses |
| `native-comparison-20261025T174041Z` | Matched native/custom comparison, 39 runs / 195 responses |
| `cpu-threads-20261025T185720Z` | Separate CPU-worker screen, 24 runs / 120 responses |

Measurements and CSVs retain their original numerical values, token IDs and
generated text. Absolute local project paths in recorded HTTP commands and log
locations are replaced with `<PROJECT_ROOT>` in this public copy. No timing or
output data was changed. These are different
experiments with different workload and observation details; do not merge their
timings into one ranking. A one-pass CPU screen is not directly comparable with
the GPU experiments. Model-load and tokenization time are excluded where the
protocol says so. See the matching reports in `docs/` and protocols in
`experiments/`.

Server logs, failed-startup folders, model assets and transient runtime files are
not included in this public snapshot. Some historical reports refer to those
local logs when describing pilots or failures. Failure descriptions and outlier
caveats remain in the reports; missing logs are not evidence of successful runs.

`scripts/check_recorded_results.py` validates the supported stored experiments
without executing the model. New benchmark runs receive their own timestamped
directories and are ignored by Git until explicitly reviewed for publication.
