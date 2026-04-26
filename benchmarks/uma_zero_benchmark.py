from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from typing import Any

import torch

GIB = 1024 ** 3
MIB = 1024 ** 2


def ensure_mps() -> None:
    if not torch.backends.mps.is_built():
        raise RuntimeError("PyTorch was not built with MPS support.")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available on this machine.")


def dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }
    try:
        return mapping[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype: {name}") from exc


def element_size(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def mib_to_elements(mib: int, dtype: torch.dtype) -> int:
    return (mib * MIB) // element_size(dtype)


def rss_gib() -> float:
    rss_kib = int(
        subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            text=True,
        ).strip()
    )
    return (rss_kib * 1024) / GIB


def sample_memory() -> dict[str, float]:
    return {
        "current_allocated_gib": torch.mps.current_allocated_memory() / GIB,
        "driver_allocated_gib": torch.mps.driver_allocated_memory() / GIB,
        "rss_gib": rss_gib(),
    }


def update_peak(peak: dict[str, float], sample: dict[str, float]) -> None:
    for key, value in sample.items():
        peak[key] = max(peak.get(key, 0.0), value)


def quantile_ms(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    index = math.ceil(q * len(ordered)) - 1
    index = max(0, min(index, len(ordered) - 1))
    return ordered[index]


def warmup_mps() -> None:
    x = torch.ones(1024, device="mps", dtype=torch.float16)
    y = x * 2
    y.sum().item()
    torch.mps.synchronize()
    del x
    del y
    gc.collect()
    torch.mps.empty_cache()
    torch.mps.synchronize()


def make_shards(master: torch.Tensor, shard_count: int) -> list[torch.Tensor]:
    usable = (master.numel() // shard_count) * shard_count
    if usable != master.numel():
        master = master[:usable]
    shard_size = master.numel() // shard_count
    return [master.narrow(0, i * shard_size, shard_size) for i in range(shard_count)]


def checksum_tensor(tensor: torch.Tensor, touch_elements: int) -> float:
    touch = min(touch_elements, tensor.numel())
    return float(tensor[:touch].sum(dtype=torch.float32).item())


def finalize_result(
    benchmark: str,
    mode: str,
    mib: int,
    dtype_name: str,
    shard_count: int,
    iterations: int,
    base: dict[str, float],
    peak: dict[str, float],
    durations_ms: list[float],
    checksum: float,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "benchmark": benchmark,
        "mode": mode,
        "tensor_mib": mib,
        "dtype": dtype_name,
        "shards": shard_count,
        "iterations": iterations,
        "base_current_allocated_gib": base["current_allocated_gib"],
        "base_driver_allocated_gib": base["driver_allocated_gib"],
        "base_rss_gib": base["rss_gib"],
        "peak_current_allocated_gib": peak["current_allocated_gib"],
        "peak_driver_allocated_gib": peak["driver_allocated_gib"],
        "peak_rss_gib": peak["rss_gib"],
        "delta_current_allocated_gib": peak["current_allocated_gib"] - base["current_allocated_gib"],
        "delta_driver_allocated_gib": peak["driver_allocated_gib"] - base["driver_allocated_gib"],
        "delta_rss_gib": peak["rss_gib"] - base["rss_gib"],
        "mean_iteration_ms": statistics.mean(durations_ms),
        "p50_iteration_ms": statistics.median(durations_ms),
        "p95_iteration_ms": quantile_ms(durations_ms, 0.95),
        "max_iteration_ms": max(durations_ms),
        "checksum": checksum,
        "machine": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "mps_recommended_max_gib": torch.mps.recommended_max_memory() / GIB,
        },
    }
    return result


def run_memory_child(args: argparse.Namespace) -> dict[str, Any]:
    ensure_mps()
    warmup_mps()
    dtype = dtype_from_name(args.dtype)
    device = torch.device("mps")
    touch_elements = max(1, (args.touch_mib * MIB) // element_size(dtype))

    master = torch.ones(mib_to_elements(args.mib, dtype), device=device, dtype=dtype)
    torch.mps.synchronize()
    base = sample_memory()
    peak = dict(base)
    durations_ms: list[float] = []
    checksum = 0.0

    for _ in range(args.iterations):
        shards = make_shards(master, args.shards)
        start = time.perf_counter()

        if args.mode == "alias":
            partials = [shard[:touch_elements].sum(dtype=torch.float32) for shard in shards]
            total = torch.stack(partials).sum()
            torch.mps.synchronize()
            checksum += float(total.item())
            sample = sample_memory()
            update_peak(peak, sample)
            del partials
            del total
        elif args.mode == "copy":
            materialized = [shard.clone() for shard in shards]
            gathered = torch.cat(materialized)
            total = gathered[:touch_elements].sum(dtype=torch.float32)
            torch.mps.synchronize()
            checksum += float(total.item())
            sample = sample_memory()
            update_peak(peak, sample)
            del materialized
            del gathered
            del total
        else:
            raise ValueError(f"Unsupported memory mode: {args.mode}")

        durations_ms.append((time.perf_counter() - start) * 1000)
        del shards
        gc.collect()

    result = finalize_result(
        benchmark="memory",
        mode=args.mode,
        mib=args.mib,
        dtype_name=args.dtype,
        shard_count=args.shards,
        iterations=args.iterations,
        base=base,
        peak=peak,
        durations_ms=durations_ms,
        checksum=checksum,
    )

    del master
    gc.collect()
    torch.mps.empty_cache()
    torch.mps.synchronize()
    return result


def run_sync_child(args: argparse.Namespace) -> dict[str, Any]:
    ensure_mps()
    warmup_mps()
    dtype = dtype_from_name(args.dtype)
    device = torch.device("mps")
    touch_elements = max(1, (args.touch_mib * MIB) // element_size(dtype))

    master = torch.ones(mib_to_elements(args.mib, dtype), device=device, dtype=dtype)
    torch.mps.synchronize()
    base = sample_memory()
    peak = dict(base)
    durations_ms: list[float] = []
    checksum = 0.0

    for _ in range(args.iterations):
        shards = make_shards(master, args.shards)
        start = time.perf_counter()
        partials = []

        for shard in shards:
            partials.append(shard[:touch_elements].sum(dtype=torch.float32))
            if args.mode == "per_shard_sync":
                torch.mps.synchronize()

        total = torch.stack(partials).sum()
        torch.mps.synchronize()
        checksum += float(total.item())
        sample = sample_memory()
        update_peak(peak, sample)
        durations_ms.append((time.perf_counter() - start) * 1000)

        del partials
        del total
        del shards
        gc.collect()

    result = finalize_result(
        benchmark="sync",
        mode=args.mode,
        mib=args.mib,
        dtype_name=args.dtype,
        shard_count=args.shards,
        iterations=args.iterations,
        base=base,
        peak=peak,
        durations_ms=durations_ms,
        checksum=checksum,
    )

    del master
    gc.collect()
    torch.mps.empty_cache()
    torch.mps.synchronize()
    return result


def parse_child_json(stdout: str) -> dict[str, Any]:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("Child process produced no output.")
    return json.loads(lines[-1])


def run_case(
    script_path: str,
    bench: str,
    mode: str,
    mib: int,
    dtype: str,
    shards: int,
    iterations: int,
    touch_mib: int,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        script_path,
        "--child",
        "--benchmark",
        bench,
        "--mode",
        mode,
        "--mib",
        str(mib),
        "--dtype",
        dtype,
        "--shards",
        str(shards),
        "--iterations",
        str(iterations),
        "--touch-mib",
        str(touch_mib),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Benchmark child failed for {bench}/{mode}/{mib} MiB\n"
            f"stdout:\n{completed.stdout}\n\nstderr:\n{completed.stderr}"
        )
    return parse_child_json(completed.stdout)


def summarize_memory(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    by_size: dict[int, dict[str, dict[str, Any]]] = {}
    for result in results:
        by_size.setdefault(result["tensor_mib"], {})[result["mode"]] = result

    for mib in sorted(by_size):
        pair = by_size[mib]
        alias = pair["alias"]
        copy = pair["copy"]
        summaries.append(
            {
                "tensor_mib": mib,
                "alias_peak_current_gib": alias["peak_current_allocated_gib"],
                "copy_peak_current_gib": copy["peak_current_allocated_gib"],
                "alias_peak_driver_gib": alias["peak_driver_allocated_gib"],
                "copy_peak_driver_gib": copy["peak_driver_allocated_gib"],
                "current_tax_ratio_pct": (
                    (copy["peak_current_allocated_gib"] - alias["peak_current_allocated_gib"])
                    / alias["peak_current_allocated_gib"]
                    * 100.0
                ),
                "driver_tax_ratio_pct": (
                    (copy["peak_driver_allocated_gib"] - alias["peak_driver_allocated_gib"])
                    / alias["peak_driver_allocated_gib"]
                    * 100.0
                ),
                "copy_vs_alias_mean_latency_ratio": (
                    copy["mean_iteration_ms"] / alias["mean_iteration_ms"]
                ),
            }
        )
    return summaries


def summarize_sync(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    by_size: dict[int, dict[str, dict[str, Any]]] = {}
    for result in results:
        by_size.setdefault(result["tensor_mib"], {})[result["mode"]] = result

    for mib in sorted(by_size):
        pair = by_size[mib]
        batched = pair["batched_sync"]
        per_shard = pair["per_shard_sync"]
        summaries.append(
            {
                "tensor_mib": mib,
                "batched_mean_ms": batched["mean_iteration_ms"],
                "per_shard_mean_ms": per_shard["mean_iteration_ms"],
                "batched_p95_ms": batched["p95_iteration_ms"],
                "per_shard_p95_ms": per_shard["p95_iteration_ms"],
                "sync_tax_ratio_pct": (
                    (per_shard["mean_iteration_ms"] - batched["mean_iteration_ms"])
                    / batched["mean_iteration_ms"]
                    * 100.0
                ),
            }
        )
    return summaries


def print_memory_table(summaries: list[dict[str, Any]]) -> None:
    print("Memory benchmark summary")
    print(
        "tensor_mib | alias_peak_current_gib | copy_peak_current_gib | "
        "current_tax_ratio_pct | copy_vs_alias_mean_latency_ratio"
    )
    for row in summaries:
        print(
            f"{row['tensor_mib']:>10} | "
            f"{row['alias_peak_current_gib']:.3f} | "
            f"{row['copy_peak_current_gib']:.3f} | "
            f"{row['current_tax_ratio_pct']:.1f} | "
            f"{row['copy_vs_alias_mean_latency_ratio']:.2f}"
        )


def print_sync_table(summaries: list[dict[str, Any]]) -> None:
    print("\nSync benchmark summary")
    print("tensor_mib | batched_mean_ms | per_shard_mean_ms | sync_tax_ratio_pct")
    for row in summaries:
        print(
            f"{row['tensor_mib']:>10} | "
            f"{row['batched_mean_ms']:.3f} | "
            f"{row['per_shard_mean_ms']:.3f} | "
            f"{row['sync_tax_ratio_pct']:.1f}"
        )


def run_parent(args: argparse.Namespace) -> dict[str, Any]:
    script_path = os.path.abspath(__file__)
    memory_results: list[dict[str, Any]] = []
    sync_results: list[dict[str, Any]] = []

    for mib in args.memory_mib:
        for mode in ("alias", "copy"):
            memory_results.append(
                run_case(
                    script_path=script_path,
                    bench="memory",
                    mode=mode,
                    mib=mib,
                    dtype=args.dtype,
                    shards=args.shards,
                    iterations=args.memory_iterations,
                    touch_mib=args.touch_mib,
                )
            )

    for mib in args.sync_mib:
        for mode in ("batched_sync", "per_shard_sync"):
            sync_results.append(
                run_case(
                    script_path=script_path,
                    bench="sync",
                    mode=mode,
                    mib=mib,
                    dtype=args.dtype,
                    shards=args.shards,
                    iterations=args.sync_iterations,
                    touch_mib=args.touch_mib,
                )
            )

    output = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
        },
        "config": {
            "dtype": args.dtype,
            "shards": args.shards,
            "memory_mib": args.memory_mib,
            "sync_mib": args.sync_mib,
            "memory_iterations": args.memory_iterations,
            "sync_iterations": args.sync_iterations,
            "touch_mib": args.touch_mib,
        },
        "memory_results": memory_results,
        "memory_summary": summarize_memory(memory_results),
        "sync_results": sync_results,
        "sync_summary": summarize_sync(sync_results),
    }

    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(output, handle, indent=2)
            handle.write("\n")

    print_memory_table(output["memory_summary"])
    print_sync_table(output["sync_summary"])
    print(f"\nSaved results to {args.output}")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--benchmark", choices=("memory", "sync"))
    parser.add_argument("--mode")
    parser.add_argument("--mib", type=int, default=256)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--touch-mib", type=int, default=1)

    parser.add_argument("--memory-mib", type=int, nargs="+", default=[256, 512, 768])
    parser.add_argument("--sync-mib", type=int, nargs="+", default=[256])
    parser.add_argument("--memory-iterations", type=int, default=3)
    parser.add_argument("--sync-iterations", type=int, default=30)
    parser.add_argument(
        "--output",
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "results",
            "uma_zero_benchmark_results.json",
        ),
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.child:
        try:
            if args.benchmark == "memory":
                result = run_memory_child(args)
            elif args.benchmark == "sync":
                result = run_sync_child(args)
            else:
                raise ValueError("Missing benchmark for child mode.")
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"error": str(exc)}))
            raise
        print(json.dumps(result))
        return

    run_parent(args)


if __name__ == "__main__":
    main()
