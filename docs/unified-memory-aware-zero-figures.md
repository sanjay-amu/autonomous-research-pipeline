# Figure Pack for "Toward Unified Memory-Aware Zero Redundancy Optimization"

This file contains recommended figures, Mermaid source, captions, and placement guidance for the paper:

- [unified-memory-aware-zero-paper.md](/Users/sanjaymishra/Projects/autonomous-research-pipeline/docs/unified-memory-aware-zero-paper.md)

The diagrams are intentionally architectural. They support the argument of the paper without overstating the benchmark scope.

## Figure 1. Discrete-Memory ZeRO vs Unified-Memory Uni-ZeRO

**Purpose**

This is the anchor figure. It makes the paper legible in one glance by contrasting the baseline discrete-memory worldview with the unified-memory worldview.

**Place it**

- Insert after Section `2.3 The Opportunity`
- This is the best place because the reader has already seen the hardware background and is ready for the conceptual contrast

**Suggested caption**

`Figure 1. Conceptual difference between copy-oriented sharding on discrete accelerators and pointer-oriented shard exposure on unified-memory SoCs.`

**Mermaid**

```mermaid
flowchart LR
    subgraph A["(a) Discrete-Memory ZeRO"]
        CPUA["CPU / Host"]
        GPUA1["GPU Rank 0\nLocal VRAM"]
        GPUA2["GPU Rank 1\nLocal VRAM"]
        BUFA["Comm Buffer"]
        CPUA --> GPUA1
        GPUA1 --> BUFA
        BUFA --> GPUA2
        GPUA2 --> CPUA
    end

    subgraph B["(b) Unified-Memory Uni-ZeRO"]
        CPUB["CPU"]
        UMB["Shared Unified Memory Pool"]
        GPUB1["GPU Logical Rank 0"]
        GPUB2["GPU Logical Rank 1"]
        MAP["Shard Mapping Table"]
        CPUB --> UMB
        GPUB1 --> UMB
        GPUB2 --> UMB
        GPUB1 --> MAP
        GPUB2 --> MAP
        MAP --> UMB
    end
```

**Why it helps**

- The left side shows transport as the primitive
- The right side shows shared residency plus address resolution
- This diagram supports the title and the abstract directly

## Figure 2. Communication Taxation on a Unified-Memory SoC

**Purpose**

This figure visualizes the paper's core criticism: the runtime still performs staging and handshake logic even when the data is already inside a shared memory pool.

**Place it**

- Insert after Section `3.3 Addressable but Not Yet Address-Managed`
- This placement works because Section 3 defines the problem and this figure summarizes it

**Suggested caption**

`Figure 2. Legacy sharding flow on a unified-memory SoC. Although the payload is already resident in shared memory, the runtime still pays for staging and synchronization semantics inherited from discrete-memory systems.`

**Mermaid**

```mermaid
sequenceDiagram
    participant R0 as Logical Rank 0
    participant BUF as Staging Buffer
    participant UM as Unified Memory
    participant R1 as Logical Rank 1

    R0->>UM: Update shard S
    R0->>BUF: Materialize shard S for transfer
    BUF->>R1: Present gathered shard S
    R1-->>R0: Ack / readiness handshake
    Note over UM,R1: Physical data already resides in a shared memory pool
    Note over BUF: Redundant allocation tax
    Note over R0,R1: Synchronization handshake tax
```

**Why it helps**

- It makes "communication taxation" concrete
- It separates physical residency from software protocol overhead
- It sets up the Uni-ZeRO replacement cleanly

## Figure 3. Uni-ZeRO Shared-State Pointer Mapping

**Purpose**

This is the design figure. It should be the centerpiece of Section 4 because it explains what Uni-ZeRO actually does.

**Place it**

- Insert in Section `4.2 Shared-State Pointer Mapping`
- Best placed immediately before the numbered list describing shard resolution

**Suggested caption**

`Figure 3. Uni-ZeRO shard resolution path. A consumer resolves a logical shard through a mapping table and binds a tensor view over an existing unified-memory allocation instead of gathering a copied buffer.`

**Mermaid**

```mermaid
flowchart TB
    REQ["Consumer requests shard S"] --> LOOKUP["Lookup S in mapping table"]
    LOOKUP --> META["Read {base_ptr, offset, shape, dtype, version}"]
    META --> CHECK{"Version visible?"}
    CHECK -- "No" --> WAIT["Wait for visibility / epoch"]
    WAIT --> VIEW
    CHECK -- "Yes" --> VIEW["Create tensor view over existing allocation"]
    VIEW --> EXEC["Execute forward/backward op"]

    subgraph TABLE["Shared-State Metadata"]
        ENTRY1["S0 -> ptr0, off0, ver0"]
        ENTRY2["S1 -> ptr1, off1, ver1"]
        ENTRY3["S2 -> ptr2, off2, ver2"]
    end

    LOOKUP -. consults .-> TABLE
```

**Why it helps**

- It translates the idea from prose into runtime steps
- It makes the "address management" claim precise
- It gives reviewers something concrete to reason about

## Figure 4. Apple Silicon Pilot Benchmark Workflow

**Purpose**

This figure explains the benchmark design quickly and keeps the evaluation section from looking like ad hoc scripting.

**Place it**

- Insert at the beginning of Section `6. Pilot Methodology on Apple Silicon`
- Put it after the introductory paragraph and before `6.1 Platform`

**Suggested caption**

`Figure 4. Pilot evaluation workflow used on Apple Silicon. The benchmark compares alias-based shard exposure against copy-based materialization and separately measures synchronization overhead using a control-plane proxy.`

**Mermaid**

```mermaid
flowchart TD
    START["Benchmark harness"] --> SETUP["Allocate master tensor on MPS"]
    SETUP --> SPLIT["Partition into logical shards"]

    SPLIT --> ALIAS["Alias path\nExpose shards by views"]
    SPLIT --> COPY["Copy path\nClone and gather shards"]
    SPLIT --> SYNC["Sync proxy\nBatched vs per-shard synchronization"]

    ALIAS --> M1["Measure current_allocated_memory()"]
    COPY --> M1
    ALIAS --> M2["Measure iteration latency"]
    COPY --> M2
    SYNC --> M3["Measure mean / p95 latency"]

    M1 --> OUT["Results tables and pilot claims"]
    M2 --> OUT
    M3 --> OUT
```

**Why it helps**

- It makes the methodology look engineered rather than improvised
- It helps justify why the benchmark is a pilot, not a DeepSpeed reproduction
- It visually separates the memory and synchronization sub-experiments

## Optional Figure 5. Prototype Runtime Components

**Purpose**

Use this only if you want one more design-oriented figure in Section 7. It is optional because Figure 3 already covers the core mechanism.

**Place it**

- Insert in Section `7.1 Components`

**Suggested caption**

`Figure 5. Minimal Uni-ZeRO prototype components for a unified-memory implementation.`

**Mermaid**

```mermaid
flowchart LR
    REG["Shard Registry"] --> MAP["Mapping Table"]
    MAP --> ALIAS["Alias Constructor"]
    MAP --> VER["Version Tracker"]
    VER --> EXEC["Execution Runtime"]
    ALIAS --> EXEC
    EXEC --> FALL["Fallback Copy Path"]
```

## Recommended placement summary

| Figure | Section | Role |
|---|---|---|
| Figure 1 | After `2.3` | Main conceptual contrast |
| Figure 2 | After `3.3` | Problem / inefficiency figure |
| Figure 3 | In `4.2` | Core design figure |
| Figure 4 | Start of `6` | Evaluation workflow |
| Figure 5 | In `7.1` | Optional implementation figure |

## Notes for later LaTeX conversion

- Keep Figure 1 and Figure 3 in the main paper even if page pressure is tight
- Move Figure 5 to an appendix first if space becomes constrained
- If Mermaid is only used for drafting, later recreate the same structure in PowerPoint, Keynote, Figma, or TikZ for a cleaner submission version
