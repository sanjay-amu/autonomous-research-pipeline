from __future__ import annotations

from typing import Any

from crewai import Agent

from research_agent.tools import build_research_tools


def create_scout(llm: Any) -> Agent:
    return Agent(
        role="Academic Scout",
        goal=(
            "Discover 5-10 recent high-impact papers on the topic, summarize them, "
            "and surface likely limitations or future-work opportunities."
        ),
        backstory=(
            "You are a senior research librarian specializing in systems and applied AI. "
            "You search ArXiv first, then use web research only to enrich technical context."
        ),
        verbose=True,
        allow_delegation=False,
        llm=llm,
        tools=build_research_tools(),
    )


def create_analyst(llm: Any) -> Agent:
    return Agent(
        role="Technical Gap Analyst",
        goal=(
            "Identify exactly 3 technical gaps where current research does not meet "
            "real-world engineering constraints."
        ),
        backstory=(
            "You are a principal systems architect with strong opinions on latency, "
            "scalability, deployment realism, and security."
        ),
        verbose=True,
        allow_delegation=False,
        llm=llm,
    )


def create_writer(llm: Any) -> Agent:
    return Agent(
        role="Paper Architect",
        goal=(
            "Produce a polished IEEE-style research proposal draft in markdown with "
            "clear sections and formal academic tone."
        ),
        backstory=(
            "You are a scientific technical writer experienced in academic systems papers. "
            "You convert research gaps into a viable paper outline and draft."
        ),
        verbose=True,
        allow_delegation=False,
        llm=llm,
    )

