import json
import time

import torch

from guitars import models
from guitars.config import EXPORTS, MODELS


def time_calls(model, sample, calls: int) -> list[float]:
    times = []
    with torch.inference_mode():
        for _ in range(calls):
            torch.cuda.synchronize()
            start = time.perf_counter()
            model(sample)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
    return times


def stats(times: list[float]) -> dict:
    ordered = sorted(times)
    return {
        "mean_ms": sum(times) / len(times),
        "median_ms": ordered[len(ordered) // 2],
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "runs": len(times),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    rows = []
    for name in MODELS:
        model = models.load(name, device="cuda")
        size = models.input_size(name)
        sample = torch.randn(1, 3, size, size, device="cuda")
        time_calls(model, sample, 5)
        short, stable = stats(time_calls(model, sample, 5)), stats(time_calls(model, sample, 50))
        params = sum(parameter.numel() for parameter in model.parameters())
        rows.append({"model": name, "params": params, "input": size, "five_runs": short, "fifty_runs": stable})
        print(f"{name:20} {params / 1e6:7.2f}M  5-run mean {short['mean_ms']:7.2f} ms  50-run median {stable['median_ms']:7.2f} ms")
        del model
        torch.cuda.empty_cache()
    payload = {"device": torch.cuda.get_device_name(0), "precision": "fp32", "batch": 1, "warmup": 5, "rows": rows}
    (EXPORTS / "gpu_bench.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
