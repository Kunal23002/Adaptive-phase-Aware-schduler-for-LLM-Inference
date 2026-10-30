"""Inspect the current environment without importing inference libraries or networking."""

from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import shutil
import sys


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    disk = shutil.disk_usage(project_root)
    packages = {}
    for name in ("pip", "mlx", "mlx-lm", "huggingface-hub", "transformers"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    print(json.dumps({
        "project_root": str(project_root),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "in_virtual_environment": sys.prefix != sys.base_prefix,
        "disk_available_gib": round(disk.free / (1024 ** 3), 2),
        "packages_in_current_environment": packages,
        "inference_executed": False,
    }, indent=2))


if __name__ == "__main__":
    main()
