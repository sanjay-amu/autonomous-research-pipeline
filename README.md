# Autonomous Research & Drafting Pipeline

CrewAI-based academic research workflow for:

- finding recent papers on a topic
- identifying research gaps
- generating a first-pass IEEE-style research proposal draft

## Architecture

Code is now split by responsibility so you can study how agents are built:

- [app.py](/Users/sanjaymishra/Projects/autonomous-research-pipeline/app.py): CLI entrypoint
- [research_agent/llm.py](/Users/sanjaymishra/Projects/autonomous-research-pipeline/research_agent/llm.py): LLM provider setup
- [research_agent/tools.py](/Users/sanjaymishra/Projects/autonomous-research-pipeline/research_agent/tools.py): ArXiv and Tavily tools
- [research_agent/agents.py](/Users/sanjaymishra/Projects/autonomous-research-pipeline/research_agent/agents.py): agent role definitions
- [research_agent/tasks.py](/Users/sanjaymishra/Projects/autonomous-research-pipeline/research_agent/tasks.py): task instructions and context handoff
- [research_agent/crew.py](/Users/sanjaymishra/Projects/autonomous-research-pipeline/research_agent/crew.py): sequential orchestration
- [docs/agent_architecture.md](/Users/sanjaymishra/Projects/autonomous-research-pipeline/docs/agent_architecture.md): design walkthrough and Mermaid diagram

```mermaid
flowchart TD
    U["User topic"] --> A["CLI app.py"]
    A --> B["Crew runner"]
    B --> C["Scout Agent"]
    C --> D["ArXiv Tool"]
    C --> E["Tavily Tool"]
    D --> F["Literature summary"]
    E --> F
    F --> G["Analyst Agent"]
    G --> H["Gap analysis"]
    H --> I["Writer Agent"]
    I --> J["research_draft.md"]
```

## What it does

The pipeline runs three agents sequentially:

1. `Scout`: searches recent ArXiv papers and gathers web research context
2. `Analyst`: synthesizes technical gaps and frames a problem statement
3. `Writer`: produces a structured markdown draft and saves it to `research_draft.md`

## Setup

```bash
cd /Users/sanjaymishra/Projects/autonomous-research-pipeline
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set at least one LLM provider:

- OpenAI: `OPENAI_API_KEY`
- Google: `GOOGLE_API_KEY`

Set `TAVILY_API_KEY` if you want better web context beyond ArXiv metadata.

## Run

```bash
python app.py "Low-latency GPU orchestration for multi-tenant Edge AI inference"
```

This generates:

- `/Users/sanjaymishra/Projects/autonomous-research-pipeline/research_draft.md`

## Recommended first test topic

Use:

`Low-latency GPU orchestration for multi-tenant Edge AI inference`

Reason:

- it is technical and current
- it has a clear systems angle
- it naturally exposes measurable research gaps around scheduling, isolation, latency, and cost
- it gives you room to build a differentiated systems proposal in Rust/C++ or distributed infrastructure

## Notes

- The writer is asked to produce a proposal draft, not a publication-ready paper.
- You still need manual validation before submission.
- ArXiv is the primary structured source here; Tavily is used only for additional clean-text context.
- The project uses CrewAI's native `LLM` wrapper rather than LangChain chat model objects.
