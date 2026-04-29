# Unified Memory-Aware ZeRO Pilot Results

## Test environment

- Machine: Apple MacBook Pro (`MacBookPro17,1`)
- Chip: Apple M1
- Unified memory: 16 GB
- OS: macOS 15.6.1
- Python: 3.12.4
- PyTorch: 2.11.0
- MPS availability: `True`
- MPS recommended max memory: 10.67 GiB

## Benchmark artifact

- Public immutable script URL:
  [uma_zero_benchmark.py](https://github.com/sanjay-amu/autonomous-research-pipeline/blob/4878771de3be12b507f25c09a419e3a95523da3d/benchmarks/uma_zero_benchmark.py)
- Public immutable raw results URL:
  [uma_zero_benchmark_m1_16gb_2026-04-25.json](https://github.com/sanjay-amu/autonomous-research-pipeline/blob/4878771de3be12b507f25c09a419e3a95523da3d/results/uma_zero_benchmark_m1_16gb_2026-04-25.json)
- Public immutable smoke-run URL:
  [uma_zero_benchmark_smoke.json](https://github.com/sanjay-amu/autonomous-research-pipeline/blob/4878771de3be12b507f25c09a419e3a95523da3d/results/uma_zero_benchmark_smoke.json)
- Local workspace script:
  [uma_zero_benchmark.py](/Users/sanjaymishra/Projects/autonomous-research-pipeline/benchmarks/uma_zero_benchmark.py)
- Local workspace raw results:
  [uma_zero_benchmark_m1_16gb_2026-04-25.json](/Users/sanjaymishra/Projects/autonomous-research-pipeline/results/uma_zero_benchmark_m1_16gb_2026-04-25.json)
- Local workspace smoke run:
  [uma_zero_benchmark_smoke.json](/Users/sanjaymishra/Projects/autonomous-research-pipeline/results/uma_zero_benchmark_smoke.json)
- Plot artifacts:
  [memory_duplication_alias_vs_copy.png](/Users/sanjaymishra/Projects/autonomous-research-pipeline/docs/memory_duplication_alias_vs_copy.png),
  [iteration_latency_alias_vs_copy.png](/Users/sanjaymishra/Projects/autonomous-research-pipeline/docs/iteration_latency_alias_vs_copy.png),
  [sync_overhead_batched_vs_per_shard.png](/Users/sanjaymishra/Projects/autonomous-research-pipeline/docs/sync_overhead_batched_vs_per_shard.png)

## Commands used

```bash
/Users/sanjaymishra/Projects/autonomous-research-pipeline/.venv/bin/python \
  /Users/sanjaymishra/Projects/autonomous-research-pipeline/benchmarks/uma_zero_benchmark.py \
  --memory-mib 256 512 1024 \
  --sync-mib 256 512 \
  --memory-iterations 3 \
  --sync-iterations 25 \
  --output /Users/sanjaymishra/Projects/autonomous-research-pipeline/results/uma_zero_benchmark_m1_16gb_2026-04-25.json
```

Additional synchronization scaling check:

```bash
/Users/sanjaymishra/Projects/autonomous-research-pipeline/.venv/bin/python \
  /Users/sanjaymishra/Projects/autonomous-research-pipeline/benchmarks/uma_zero_benchmark.py \
  --child --benchmark sync --mode batched_sync --mib 512 --dtype float16 --shards 8 --iterations 25 --touch-mib 1

/Users/sanjaymishra/Projects/autonomous-research-pipeline/.venv/bin/python \
  /Users/sanjaymishra/Projects/autonomous-research-pipeline/benchmarks/uma_zero_benchmark.py \
  --child --benchmark sync --mode per_shard_sync --mib 512 --dtype float16 --shards 8 --iterations 25 --touch-mib 1
```

## Memory duplication results

The benchmark compares:

- `alias`: shard exposure by views over a single backing allocation
- `copy`: shard exposure by clone plus materialization into a gathered buffer

Primary metric:

- `peak_current_allocated_gib`, from `torch.mps.current_allocated_memory()`

Results:

| Tensor size | Alias peak current | Copy peak current | Relative increase | Alias mean iter | Copy mean iter |
|---|---:|---:|---:|---:|---:|
| 256 MiB | 0.250 GiB | 0.750 GiB | 200.0% | 13.67 ms | 36.87 ms |
| 512 MiB | 0.500 GiB | 1.500 GiB | 200.0% | 11.92 ms | 119.46 ms |
| 1024 MiB | 1.000 GiB | 3.000 GiB | 200.0% | 11.32 ms | 266.74 ms |

Observed interpretation:

- The alias path stayed effectively flat at the base allocation size.
- The copy path expanded live allocation to roughly `3x` the base tensor footprint.
- At 1 GiB tensor size, the copy path was `23.6x` slower in mean iteration time than the alias path.

Paper-safe takeaway:

> In this Apple M1 pilot, copy-based shard materialization increased peak live MPS allocation by approximately 200% relative to alias-based exposure, with the peak rising from 1.00 GiB to 3.00 GiB for a 1 GiB tensor.

## Synchronization proxy results

The synchronization benchmark compares:

- `batched_sync`: one synchronization point per iteration
- `per_shard_sync`: one synchronization point after each logical shard

This is a proxy for coordination overhead, not a production all-gather implementation.

Results with `4` logical shards:

| Tensor size | Batched mean | Per-shard mean | Relative increase | Batched p95 | Per-shard p95 |
|---|---:|---:|---:|---:|---:|
| 256 MiB | 9.58 ms | 10.35 ms | 8.0% | 11.58 ms | 13.61 ms |
| 512 MiB | 9.11 ms | 10.62 ms | 16.7% | 13.12 ms | 13.92 ms |

Additional scaling check with `8` logical shards at `512 MiB`:

| Shards | Batched mean | Per-shard mean | Relative increase | Batched p95 | Per-shard p95 |
|---|---:|---:|---:|---:|---:|
| 8 | 9.71 ms | 11.83 ms | 21.8% | 13.89 ms | 15.35 ms |

Observed interpretation:

- Per-shard synchronization added measurable overhead even though the data remained resident in unified memory.
- The overhead increased as logical partitioning became finer, which is consistent with a control-plane tax rather than a payload-transport cost.

Paper-safe takeaway:

> On the same Apple M1 system, a per-shard synchronization policy added between 8.0% and 21.8% mean iteration overhead relative to batched synchronization, depending on tensor size and shard count.

## Metric caveats

- `torch.mps.current_allocated_memory()` was the most stable signal for live tensor footprint.
- `torch.mps.driver_allocated_memory()` was more allocator-cache-sensitive, especially at smaller sizes.
- Process RSS did not track GPU-visible allocation reliably enough to use as the primary figure.
- The synchronization benchmark is a proxy microbenchmark and should be described as such in the paper.

## Recommended wording for the paper

Use:

- "pilot microbenchmark on Apple M1 with PyTorch MPS"
- "alias-based shard exposure versus copy-based materialization"
- "synchronization proxy benchmark"
- "peak live MPS allocation"

Avoid:

- "full DeepSpeed ZeRO Stage 3 benchmark on Apple Silicon"
- "all communication overhead eliminated"
- "production training throughput result"
