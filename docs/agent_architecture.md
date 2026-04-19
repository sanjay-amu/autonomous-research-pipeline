# Agent Architecture

This project is a small but real agent system. Each file maps to one core agent-engineering concern.

## Mermaid Diagram

```mermaid
flowchart TD
    U["User Input<br/>research_topic"] --> A["app.py<br/>CLI entrypoint"]
    A --> B["build_llm()<br/>research_agent/llm.py"]
    A --> C["run_pipeline()<br/>research_agent/crew.py"]
    C --> D["Scout Agent"]
    C --> E["Analyst Agent"]
    C --> F["Writer Agent"]
    D --> G["ArXiv Tool"]
    D --> H["Tavily Tool"]
    G --> I["Recent papers + abstracts"]
    H --> J["Industry context"]
    I --> K["Scout Task Output"]
    J --> K
    K --> L["Analyst Task"]
    L --> M["Research gaps + problem statement"]
    M --> N["Writer Task"]
    N --> O["research_draft.md"]
```

## Module Map

- `app.py`: thin CLI entrypoint
- `research_agent/llm.py`: chooses and configures the LLM provider
- `research_agent/tools.py`: external capabilities available to agents
- `research_agent/agents.py`: role definitions and behavior prompts
- `research_agent/tasks.py`: the actual work instructions and context passing
- `research_agent/crew.py`: orchestration layer that wires agents and tasks together
- `research_agent/output.py`: normalizes CrewAI output into plain text

## How The Agent Works

An agent is not just a model call. In this project it is:

1. `LLM`
   The reasoning engine. Here it is OpenAI or Gemini through CrewAI's `LLM` wrapper.
2. `Role + Goal + Backstory`
   The behavioral contract. This is what makes one model act like a researcher, critic, or writer.
3. `Tools`
   Controlled capabilities. Only the Scout gets search tools because only it should gather evidence.
4. `Task`
   A bounded job with explicit deliverables. This is what keeps the system predictable.
5. `Context`
   Output from earlier tasks passed into later tasks. That is how the Analyst sees the Scout's findings.

## Why This Design Is Useful

- It separates retrieval from reasoning.
- It keeps tool use limited to the agent that actually needs it.
- It makes each stage inspectable, which is critical for debugging.
- It scales cleanly if you later add topic discovery, novelty scoring, or review agents.

## What To Learn From This

When building agents, the important engineering boundaries are:

- `model selection`
- `tool contract`
- `task contract`
- `state handoff`
- `output validation`

That is the real tech stack of agent systems. The persona text matters, but much less than these boundaries.
