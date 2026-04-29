# Toward Unified Memory-Aware Zero Redundancy Optimization: A Position Paper and Apple Silicon Pilot Study

## Abstract

The Zero Redundancy Optimizer (ZeRO) and related sharding systems have become standard techniques for scaling large model training by partitioning optimizer states, gradients, and parameters across multiple accelerators. Their design assumptions, however, are rooted in discrete-memory systems in which device memory is physically separated and data exchange must be implemented as explicit communication. This assumption is well matched to multi-GPU clusters connected by PCIe, NVLink, or InfiniBand, but it is increasingly mismatched to unified-memory System-on-Chip (SoC) platforms in which CPU and GPU share a common physical memory pool. In such environments, software may continue to pay for staging, serialization, synchronization, and control-plane coordination even when the underlying hardware no longer requires copy-centric transfer semantics.

This paper argues that state sharding on homogeneous unified-memory systems should evolve from a data-movement abstraction toward an address-management abstraction. We introduce Unified Memory-Aware Zero Redundancy Optimization (Uni-ZeRO), a pointer-centric design in which tensor exchange is modeled as shared-state pointer mapping rather than gather-and-copy communication. We identify two primary sources of waste inherited from discrete-memory runtimes: redundant staging allocation and unnecessary synchronization handshakes. Because access to large GPU clusters is not assumed, we frame the work as a position paper with a pilot methodology and prototype design rather than a production-scale benchmark study. The paper contributes a systems argument, an implementation sketch, and a reproducible Apple Silicon evaluation plan that can be executed on commodity macOS hardware using PyTorch MPS memory counters, OS signpost tracing, and process-level telemetry. Our central claim is not that ZeRO is obsolete, but that current sharding abstractions are hardware-blind to unified memory and therefore leave an important optimization opportunity unexplored.

## 1. Introduction

Memory efficiency has become the primary bottleneck in training and fine-tuning modern large language models. Over the last several years, the dominant systems response has been state sharding: partitioning parameters, gradients, and optimizer states across devices so that no single accelerator must hold the full training state at all times. ZeRO and related techniques, including Fully Sharded Data Parallel (FSDP), represent major advances in this direction and have enabled training runs that would otherwise exceed the memory capacity of individual accelerators [1, 2].

These systems were developed for a hardware regime in which accelerator memory is partitioned by physical boundaries. On a conventional multi-GPU server, model state exchange is a real transport problem. A shard needed by another rank must be materialized, scheduled, transmitted over an interconnect, received, and synchronized before use. Under that model, communication-aware algorithms such as reduce-scatter and all-gather are both necessary and effective.

Unified-memory SoCs change this premise. Apple Silicon platforms expose GPU devices with unified memory, meaning the CPU and GPU share the same physical memory pool [3]. PyTorch's MPS backend allows model execution on that GPU while still relying on host-visible unified memory abstractions [4]. This creates an architectural tension. At the hardware level, the "remote" tensor shard may already reside in a memory pool addressable by the consumer. At the software level, the runtime may still behave as though each logical rank owns a separate memory island that requires explicit copy-oriented coordination.

This paper examines that mismatch. We argue that unified-memory systems reveal a blind spot in prevailing sharding abstractions: they optimize redundancy across device-local state, but they do not reconsider whether data movement itself remains the right primitive when the underlying memory substrate is shared. The result is what we refer to as communication taxation: software-induced memory duplication, staging overhead, and synchronization cost that persist even when the hardware path no longer justifies them.

The paper does not claim a full reimplementation of ZeRO or a definitive benchmark against production CUDA clusters. Such a claim would require access to hardware and runtime support beyond the scope of this study. Instead, we make three narrower and defensible contributions:

1. We identify the discrete-memory assumptions that underlie conventional sharding runtimes and show why they are poorly aligned with homogeneous unified-memory SoCs.
2. We propose Uni-ZeRO, a unified-memory-aware design in which shard exchange is reduced to pointer mapping and address ownership rather than copy-based transport.
3. We define a pilot evaluation methodology that can be executed on Apple Silicon workstations to quantify software-induced duplication and synchronization overhead without claiming unsupported production equivalence to DeepSpeed on CUDA clusters.

The broader thesis is that future memory-optimization research for large models should distinguish between topology-aware sharding and topology-invariant sharding. ZeRO solved the former problem for discrete accelerators. Unified memory raises the possibility that a different solution class is needed for the latter.

## 2. Background and Motivation

### 2.1 ZeRO and the Discrete-Memory Assumption

ZeRO reduces memory redundancy by partitioning optimizer state, gradients, and parameters across data-parallel workers [1]. Its success rests on a simple systems fact: in a cluster of discrete accelerators, each worker has limited local high-bandwidth memory, so redundant replication is prohibitively expensive. Communication is therefore the price paid to reduce memory footprint.

That trade-off is sensible on hardware in which memory ownership is physically partitioned. If rank A needs a shard from rank B, the runtime must arrange a real transfer over a transport link. Even highly optimized collective libraries fundamentally operate within this copy-and-synchronize model.

### 2.2 Unified Memory on Apple Silicon

Apple documents unified memory as a device property indicating that the GPU shares all of its memory with the CPU [3]. Apple also documents that, on Apple GPUs, shared storage places data in system memory accessible to both CPU and GPU, and that this is the default mode for many resources [5]. These are not merely implementation details; they alter the systems cost model. In particular, the penalties associated with host-device duplication and dedicated VRAM boundaries are reduced or eliminated relative to discrete GPU architectures.

PyTorch's MPS backend provides a practical software path for executing tensor workloads on Apple GPUs [4]. It also exposes allocator telemetry such as `current_allocated_memory()` and `driver_allocated_memory()` through `torch.mps`, enabling process-level observation of GPU-visible memory pressure [6]. In addition, `torch.mps.profiler` can emit OS signposts for inspection through Xcode Instruments, making it possible to study synchronization patterns and command-buffer timing on commodity Apple hardware [6].

### 2.3 The Opportunity

Unified memory does not imply that all synchronization costs disappear or that every buffer should be CPU-visible. Apple explicitly distinguishes shared, private, and memoryless storage modes, and correct synchronization is still required for coherency and correctness [5]. The point is narrower: when the physical memory substrate is shared, a sharding runtime should not automatically inherit the full copy-oriented control flow designed for physically separate memories. This opens a design space in which sharding can be reframed around indirection, ownership tables, and address remapping.

Figure 1 is best placed here to contrast the conventional copy-and-transport view of state sharding with the shared-residency, pointer-oriented view proposed in this paper.

## 3. Problem Statement: Communication Taxation on Unified Memory Systems

We use the term communication taxation to describe software overhead that persists from discrete-memory assumptions even when the target platform offers a shared physical memory pool.

### 3.1 Redundant Staging Allocation

In a discrete-memory design, communication commonly involves temporary materialization buffers used to stage outgoing or incoming tensor shards. Such buffers are justified because data must cross a hardware boundary. In a unified-memory system, the same logical operation may still allocate extra buffers even though the data never leaves a shared physical pool. The result is avoidable pressure on total system RAM and on the GPU driver's working set.

Let:

- `M_total` denote total physical unified memory available to the system,
- `S_model` denote the live model state required for execution,
- `B_stage` denote temporary staging or communication buffers,
- `B_ctrl` denote runtime metadata and control-plane bookkeeping.

Then the practically usable memory is:

```text
M_eff = M_total - (S_model + B_stage + B_ctrl)
```

On a perfectly unified-memory-aware implementation, `B_stage` should approach zero for logically local shard exposure. In a legacy sharding path, `B_stage` may scale with the number of logical ranks, tensor partitions, or communication phases even though the hardware does not require a transfer.

### 3.2 Unnecessary Synchronization Handshakes

Collective-style sharding protocols assume that ranks must negotiate readiness, completion, or ordering around data transfers. On discrete systems, this is essential. On homogeneous SoCs, at least part of that protocol may become control-plane overhead without corresponding transport work. The runtime can still spend time coordinating a copy that is no longer the dominant cost.

This leads to a second inefficiency: synchronization handshakes whose cost is inherited from distributed semantics rather than from actual physical communication. The hypothesis is not that barriers disappear, but that their relative weight increases when payload transport is replaced by local memory visibility.

### 3.3 Addressable but Not Yet Address-Managed

The key architectural paradox is straightforward: the consumer may conceptually treat a tensor shard as remote even when the hardware can already address it locally. Existing abstractions are therefore solving a data-placement problem that has partially transformed into an address-resolution problem.

Figure 2 is best placed here because it summarizes the two forms of communication taxation introduced by legacy sharding semantics on unified-memory hardware.

## 4. Proposed Design: Uni-ZeRO

We propose Unified Memory-Aware Zero Redundancy Optimization (Uni-ZeRO), a conceptual redesign of sharded state management for homogeneous SoCs. Uni-ZeRO does not assume that all distributed environments are unified-memory systems. Instead, it introduces a runtime specialization for platforms in which the CPU and GPU share a physical addressable memory pool.

### 4.1 Design Principle

The core design principle is:

```text
If a shard is already physically resident in a shared memory pool,
exposing that shard should be modeled as address management, not transport.
```

In practice, this means replacing copy-centric gather logic with shared-state pointer mapping. Instead of materializing a destination buffer and copying shard data into it, the runtime updates metadata that maps a logical shard identifier to an already-resident backing allocation.

### 4.2 Shared-State Pointer Mapping

Uni-ZeRO maintains a global or process-shared mapping table:

```text
ShardID -> {base_ptr, offset, shape, dtype, owner, version}
```

Figure 3 is best placed here to show the shard-resolution path from logical request to tensor-view binding over an existing unified-memory allocation.

When a consumer requires shard `s`:

1. It resolves `s` through the mapping table.
2. It validates version or epoch metadata.
3. It binds or views the underlying allocation without materializing a second transport buffer.

In this design, the logical all-gather path becomes an address-resolution operation plus any coherency logic required by the platform.

### 4.3 Pseudocode Sketch

```text
function resolve_shard(shard_id, consumer_epoch):
    entry = mapping_table[shard_id]
    if entry.version < consumer_epoch:
        wait_for_visibility(entry.version, consumer_epoch)
    return make_tensor_view(entry.base_ptr, entry.offset, entry.shape, entry.dtype)
```

The runtime still needs correctness mechanisms, including versioning, dependency tracking, and possible fallback copies for unsupported kernels. However, the default path on unified memory should be alias-first rather than copy-first.

### 4.4 Fallback Behavior

Uni-ZeRO is not an argument against transport-based sharding on discrete accelerators. Rather, it is a topology-specialized branch:

- On discrete GPU clusters: retain collective communication.
- On unified-memory SoCs: prefer shared mapping, aliasing, and local address resolution.
- On hybrid systems: dynamically choose the path according to storage mode, device topology, and kernel requirements.

## 5. Research Questions and Hypotheses

This paper is driven by the following research questions.

### RQ1

Does a copy-oriented sharding abstraction introduce measurable memory overhead on unified-memory Apple Silicon platforms beyond the live tensor state required for execution?

Hypothesis: yes. A runtime that materializes gather or staging buffers will consume more unified memory than an alias-based prototype operating on the same logical shards.

### RQ2

Does the control plane of legacy sharding semantics impose measurable synchronization overhead even when payload movement is reduced or eliminated?

Hypothesis: yes. Barrier-like coordination and readiness checks remain visible in CPU-side timing and OS signpost traces even after the payload path is simplified.

### RQ3

Can a pointer-centric prototype demonstrate the feasibility of replacing copy-based shard exposure with address mapping on a commodity Apple Silicon workstation?

Hypothesis: yes. A pilot implementation can show functional equivalence for selected tensor access patterns while reducing temporary memory allocation and control-flow complexity.

## 6. Pilot Methodology on Apple Silicon

Because access to large CUDA clusters is not assumed, we propose a pilot methodology intentionally designed for macOS and PyTorch MPS. The goal is not to claim production DeepSpeed parity. The goal is to quantify software-induced waste under unified memory and to validate the feasibility of a pointer-centric alternative.

Figure 4 is best placed here to present the benchmark workflow before the paper enters the platform and experiment subsections.

### 6.1 Platform

Recommended test environment:

- Apple Silicon Mac with unified memory,
- macOS with Apple GPU support,
- PyTorch with MPS enabled,
- Xcode Instruments for OS signpost inspection.

Platform features should be documented explicitly, including total RAM, chip model, PyTorch version, and whether `torch.backends.mps.is_available()` returns true.

### 6.2 Experiment A: Memory Duplication Microbenchmark

Objective: quantify the gap between alias-first tensor exposure and copy-first shard materialization.

Method:

1. Allocate a large tensor or set of tensors on `mps`.
2. Implement an alias path that exposes logical shards through views, offsets, or metadata indirection.
3. Implement a copy path that materializes gathered shards into fresh buffers.
4. Repeat both paths under identical tensor sizes and access frequencies.
5. Record:
   - `torch.mps.current_allocated_memory()`,
   - `torch.mps.driver_allocated_memory()`,
   - process resident set size,
   - wall-clock latency per logical gather.

Primary metric:

```text
Memory Tax Ratio = (PeakCopyPath - PeakAliasPath) / PeakAliasPath
```

This experiment does not require DeepSpeed to be fully operational on MPS. It isolates the architectural question directly: how much memory is consumed when the runtime chooses materialization instead of aliasing on a unified-memory device.

### 6.3 Experiment B: Control-Plane Synchronization Overhead

Objective: estimate the non-payload cost of shard coordination once physical data movement is minimized.

Method:

1. Emulate logical ranks within one process or across lightweight worker processes.
2. Replace payload copies with shared-memory visibility or pre-exposed references.
3. Preserve barrier, epoch, or readiness coordination.
4. Measure end-to-end latency of the synchronization path separately from tensor math.

Possible metrics:

- CPU time spent in synchronization calls,
- duration of idle gaps around command submission,
- per-iteration overhead as shard count increases.

The point is to isolate control-plane cost from transport cost. If significant overhead remains after payload copies are removed, that overhead supports the paper's argument that legacy sharding semantics overfit discrete-memory assumptions.

### 6.4 Experiment C: MPS Signpost Trace Inspection

Objective: inspect GPU/CPU interaction during alias-based and copy-based execution on Apple Silicon.

Method:

1. Wrap the benchmark with `torch.mps.profiler.profile()`.
2. Capture OS signposts.
3. Inspect traces in Instruments to identify command-buffer gaps, host-side waits, and differences in allocator behavior between the alias and copy paths.

The MPS signpost path is important because `torch.profiler` does not expose a dedicated `ProfilerActivity.MPS` mode in the official API [7]. Therefore, Apple-platform profiling should rely on MPS-specific tracing rather than CUDA-oriented assumptions.

## 7. Prototype Implementation Sketch

The minimal prototype does not need to reproduce all of ZeRO Stage 3. It only needs to demonstrate the central design claim.

### 7.1 Components

- A shard registry storing base allocation pointers and metadata.
- An alias constructor that returns tensor views over shared allocations.
- A versioning mechanism to track when a shard becomes visible to consumers.
- A fallback copy path for unsupported access patterns.

If space permits, Figure 5 can be placed here to summarize the minimal runtime components required for a Uni-ZeRO prototype.

### 7.2 Minimal Execution Flow

1. Allocate a master parameter buffer on `mps`.
2. Partition it logically into shards.
3. Register each shard in the mapping table.
4. For "gather," return views instead of materialized copies whenever possible.
5. After updates, advance shard version metadata rather than broadcasting full buffers.

### 7.3 What the Prototype Demonstrates

The prototype is intended to answer a narrow question:

Can a unified-memory-aware runtime expose logically sharded state without defaulting to copy-based communication semantics?

If yes, then the broader research direction is justified even before production-scale training support exists.

## 8. Expected Contributions

This paper is valuable even under limited hardware because the contribution is conceptual and systems-oriented, not merely benchmark-oriented.

### 8.1 Architectural Contribution

It identifies a hardware-software mismatch between discrete-memory sharding abstractions and unified-memory SoCs.

### 8.2 Systems Contribution

It proposes Uni-ZeRO, a concrete pointer-centric design with clear runtime responsibilities and fallback behavior.

### 8.3 Methodological Contribution

It defines a reproducible pilot methodology for measuring memory duplication and control-plane overhead on commodity Apple Silicon systems.

### 8.4 Practical Contribution

It gives workstation and edge-ML researchers a realistic path to study memory optimization without requiring access to large GPU clusters.

## 9. Claim Boundaries and Limitations

These boundaries should remain explicit in any submission or public profile use.

1. This paper does not claim that DeepSpeed ZeRO has been fully benchmarked on Apple MPS as a supported production configuration.
2. This paper does not claim that all synchronization overhead vanishes on unified memory; correctness barriers and storage-mode constraints still matter.
3. This paper does not claim universal performance gains across all kernels, operators, or heterogeneous systems.
4. This paper does not report production-scale training throughput on 100B-parameter models.
5. Any measured improvements should be described as pilot results on Apple Silicon unless and until they are validated on additional hardware.

These limitations do not weaken the paper; they make it credible.

## 10. Why This Paper Is Still a Good Choice Under Limited Resources

For a resource-constrained researcher, this topic remains strong if framed correctly.

First, the paper addresses a real systems transition. Unified memory is not a hypothetical direction; it is already exposed in production Apple hardware and increasingly relevant to workstation and edge inference settings. Second, the contribution is not dependent on possessing a large GPU cluster. The core insight concerns the mismatch between software abstractions and memory topology, which can be studied through systems modeling, allocator telemetry, and carefully controlled pilot benchmarks. Third, a position-plus-pilot paper is often stronger than an overclaimed benchmark paper because it makes an original architectural argument without fabricating scale.

For an EB1-oriented profile, originality and systems insight matter more than oversized but weakly supported claims. A paper that clearly identifies a previously under-discussed mismatch, proposes a coherent design direction, and defines a reproducible experimental framework is much more defensible than a paper that promises production-level ZeRO replacement without the data to support it.

## 11. Discussion

The deeper implication of this work is that state sharding should not be viewed as a single fixed abstraction. It is a family of techniques whose optimal implementation depends on memory topology. ZeRO was a major step forward because it recognized that replication overhead could be traded for communication on discrete accelerators. Unified-memory systems suggest a second shift: once the memory substrate changes, the communication primitive itself may need to be reconsidered.

This perspective is likely relevant beyond Apple Silicon. Any future accelerator stack that exposes sufficiently coherent shared memory across compute agents could benefit from topology-specialized sharding semantics. Even when a full pointer-swapping runtime is not possible, the design principle may still reduce staging duplication or simplify control flow.

## 12. Conclusion

This paper argues that conventional sharding runtimes inherit assumptions from discrete-memory accelerator systems that are increasingly mismatched to unified-memory SoCs. We identify two forms of communication taxation on such systems: redundant staging allocation and unnecessary synchronization handshakes. In response, we propose Uni-ZeRO, a unified-memory-aware design that reframes shard exchange as address management through shared-state pointer mapping. Because large-cluster benchmarking is outside the scope of this study, we position the work as a systems argument and Apple Silicon pilot methodology rather than a production-scale replacement claim. This narrower framing remains scientifically useful: it highlights an underexplored optimization space, defines a reproducible path for initial evaluation, and motivates future work on topology-aware sharding runtimes for the next generation of AI infrastructure.

## Appendix A. April 2026 Apple M1 Pilot Measurements

We executed the pilot microbenchmark described in Section 6 on an Apple M1 MacBook Pro with 16 GB unified memory, macOS 15.6.1, Python 3.12.4, and PyTorch 2.11.0 with MPS enabled. The benchmark artifact and raw results are publicly available at commit-pinned GitHub URLs [8, 9].

For the memory-duplication test, the most stable metric was peak live MPS allocation as reported by `torch.mps.current_allocated_memory()`. Using `float16` tensors partitioned into four logical shards, the alias-based path remained effectively flat at the base allocation size, while the copy-based materialization path reached approximately three times the live allocation footprint. Specifically, a 256 MiB tensor reached 0.25 GiB in alias mode versus 0.75 GiB in copy mode; a 512 MiB tensor reached 0.50 GiB versus 1.50 GiB; and a 1024 MiB tensor reached 1.00 GiB versus 3.00 GiB. In the largest case, the copy-based path was also 23.6 times slower in mean iteration latency than the alias-based path.

For the synchronization proxy benchmark, we compared batched synchronization against per-shard synchronization while keeping the underlying tensor resident in unified memory. With four logical shards, per-shard synchronization increased mean iteration time from 9.58 ms to 10.35 ms at 256 MiB and from 9.11 ms to 10.62 ms at 512 MiB, corresponding to 8.0% and 16.7% overhead, respectively. In a supplementary scaling check at 512 MiB with eight logical shards, the overhead increased to 21.8%, with mean iteration time rising from 9.71 ms to 11.83 ms. These measurements do not constitute a full ZeRO implementation benchmark, but they do support the narrower claim that copy-centric and fine-grained synchronization semantics can impose measurable cost on unified-memory Apple Silicon systems.

## References

[1] S. Rajbhandari, J. Rasley, O. Ruwase, and Y. He, "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models," SC20: International Conference for High Performance Computing, Networking, Storage and Analysis, 2020. Microsoft Research publication: https://www.microsoft.com/en-us/research/publication/zero-memory-optimizations-toward-training-trillion-parameter-models/

[2] PyTorch Team, "Fully Sharded Data Parallel: faster AI training with fewer GPUs," PyTorch Blog, 2022. https://pytorch.org/blog/introducing-pytorch-fully-sharded-data-parallel-api/

[3] Apple Developer Documentation, "`MTLDevice.hasUnifiedMemory`." https://developer.apple.com/documentation/metal/mtldevice/hasunifiedmemory

[4] PyTorch Documentation, "MPS backend." https://docs.pytorch.org/docs/stable/notes/mps

[5] Apple Developer Documentation, "Choosing a Resource Storage Mode for Apple GPUs." https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus

[6] PyTorch Documentation, "`torch.mps` package." https://docs.pytorch.org/docs/stable/mps.html

[7] PyTorch Documentation, "`torch.profiler`." https://docs.pytorch.org/docs/stable/profiler.html

[8] Benchmark artifact: https://github.com/sanjay-amu/autonomous-research-pipeline/blob/4878771de3be12b507f25c09a419e3a95523da3d/benchmarks/uma_zero_benchmark.py

[9] Pilot measurements: https://github.com/sanjay-amu/autonomous-research-pipeline/blob/4878771de3be12b507f25c09a419e3a95523da3d/results/uma_zero_benchmark_m1_16gb_2026-04-25.json
