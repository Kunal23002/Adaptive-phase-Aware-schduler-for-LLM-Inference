"""Run offline validators against the reviewed public benchmark snapshots."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CHECKS = (
    ("validate_traditional_results.py", "traditional-policies-20261025T004919Z"),
    ("validate_phase_results.py", "phase-policies-20261025T033609Z"),
    ("validate_adaptive_results.py", "adaptive-20261025T073640Z"),
    ("validate_feedback_results.py", "feedback-20261025T165106Z"),
    ("validate_native_comparison.py", "native-comparison-20261025T174041Z"),
    ("validate_cpu_threads.py", "cpu-threads-20261025T185720Z"),
    ("summarize_chunk_sweep.py", "chunk-sweep-20261025T001156Z"),
)


def main():
    for validator, snapshot in CHECKS:
        subprocess.run([
            sys.executable, str(ROOT / "scripts" / validator),
            str(ROOT / "results" / snapshot / "measurements.json"),
        ], cwd=ROOT, check=True)
    print(f"PASS: {len(CHECKS)} recorded experiment checks; no inference executed.")


if __name__ == "__main__":
    main()
