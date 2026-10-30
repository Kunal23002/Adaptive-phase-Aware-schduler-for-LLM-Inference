"""Run a tiny offline generation using an already-downloaded local model."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "models/Llama-3.2-3B-Instruct-4bit",
    )
    args = parser.parse_args()
    model_path = args.model.resolve()
    for filename in ("config.json", "model.safetensors", "tokenizer.json"):
        if not (model_path / filename).is_file():
            parser.error(f"Missing local model file: {model_path / filename}")

    # Import only after checking the local path. Never pass a Hub ID to load.
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(str(model_path))
    question = "What is 2 + 2? Answer with one number."
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    text = generate(
        model, tokenizer, prompt=prompt, max_tokens=16,
        sampler=make_sampler(temp=0.0), verbose=False,
    )
    mx.synchronize()
    print(json.dumps({
        "check": "single_request_smoke_not_a_benchmark",
        "model_path": str(model_path),
        "mlx_lm_version": version("mlx-lm"),
        "mlx_version": version("mlx"),
        "device": mx.device_info()["device_name"],
        "prompt": question,
        "max_new_tokens": 16,
        "response": text,
    }, indent=2))
    if not text.strip():
        raise SystemExit("Smoke check failed: empty model response")


if __name__ == "__main__":
    main()
